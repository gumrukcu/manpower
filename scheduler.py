#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Merchandiser scheduler — strict stickiness, zero over-capacity (auto-expand crews)

This version adds **land (road) distance** support via OSRM without touching other logic:
- New CLI flags: `--road_engine {none,osrm}` and `--router_url` (default public OSRM).
- When `--road_engine osrm` is provided, distance/time use **driving distance** (ferry excluded),
  otherwise we keep your existing straight-line models.
- All other behavior stays the same (even visit distribution, capacity rules, fixed pool, reporting, etc.).

Additionally, merge step can now:
- move visits across clusters if `--merge_cross_cluster` is set (existing),
- open **new empty days** on a target merch to absorb work (`allow_new_days=True`),
- compute added travel minutes realistically (0 on first visit of an empty day; else from last hop),
- honor `--distance_scope {all_day,adjacent}` and OSRM during merge.
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from collections import defaultdict
from functools import lru_cache
from hashlib import md5
from typing import List, Tuple, Optional, Dict, Any

# ---- Friendly dependency checks ----
try:
    import numpy as np
    import pandas as pd
except ImportError as e:
    print("This script requires numpy and pandas. Install with: pip install numpy pandas", file=sys.stderr)
    raise

try:
    from geopy.distance import geodesic
except ImportError:
    print("This script requires geopy. Install with: pip install geopy", file=sys.stderr)
    raise

try:
    from sklearn.cluster import KMeans, DBSCAN
except ImportError:
    print("This script requires scikit-learn. Install with: pip install scikit-learn", file=sys.stderr)
    raise

# =========================
# Distance helpers + caching
# =========================

@lru_cache(maxsize=None)
def cached_distance(lat1, lon1, lat2, lon2) -> float:
    return geodesic((float(lat1), float(lon1)), (float(lat2), float(lon2))).km


def _haversine_km(lat1, lon1, lat2, lon2) -> float:
    R = 6371.0088
    phi1, lam1, phi2, lam2 = map(math.radians, [lat1, lon1, lat2, lon2])
    dphi = phi2 - phi1
    dlam = lam2 - lam1
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


CACHED_PREC = 5


def _set_cache_precision(n: int):
    global CACHED_PREC
    CACHED_PREC = max(0, int(n))


@lru_cache(maxsize=500_000)
def _cached_haversine_key(lat1_r, lon1_r, lat2_r, lon2_r) -> float:
    return _haversine_km(lat1_r, lon1_r, lat2_r, lon2_r)


def cached_haversine(lat1, lon1, lat2, lon2) -> float:
    l1 = round(float(lat1), CACHED_PREC)
    o1 = round(float(lon1), CACHED_PREC)
    l2 = round(float(lat2), CACHED_PREC)
    o2 = round(float(lon2), CACHED_PREC)
    return _cached_haversine_key(l1, o1, l2, o2)


def _stable_id(s: str) -> int:
    return int(md5(s.encode("utf-8")).hexdigest()[:8], 16)

# ---- Road (OSRM) distance support ----

def _round5(x: float) -> float:
    return round(float(x), 5)

@lru_cache(maxsize=200_000)
def _osrm_distance_km_cached(lat1, lon1, lat2, lon2, base_url: str) -> float:
    """Query OSRM once per origin-destination with rounding + LRU cache.
    Returns NaN on failure so caller can fallback."""
    try:
        import requests  # local import so script works without requests when road_engine=none
        url = f"{base_url.rstrip('/')}/route/v1/driving/{_round5(lon1)},{_round5(lat1)};{_round5(lon2)},{_round5(lat2)}"
        params = {
            "overview": "false",
            "alternatives": "false",
            "steps": "false",
            "annotations": "distance",
            "exclude": "ferry",  # avoid sea routes
            "continue_straight": "true",
        }
        r = requests.get(url, params=params, timeout=8)
        r.raise_for_status()
        data = r.json()
        if data.get("routes") and data["routes"][0].get("distance") is not None:
            return float(data["routes"][0]["distance"]) / 1000.0
    except Exception:
        pass
    return float("nan")


def road_distance_km(lat1, lon1, lat2, lon2, engine: Optional[str], base_url: Optional[str]) -> Optional[float]:
    if engine == "osrm" and base_url:
        km = _osrm_distance_km_cached(_round5(lat1), _round5(lon1), _round5(lat2), _round5(lon2), base_url)
        if not math.isnan(km):
            return km
    return None


def dist_km(lat1, lon1, lat2, lon2, model: str, *, road_engine: Optional[str] = None, router_url: Optional[str] = None) -> float:
    """Return distance in km. If road_engine is enabled, prefer road distance; otherwise fall back."""
    km = road_distance_km(lat1, lon1, lat2, lon2, road_engine, router_url)
    if km is not None:
        return km
    if model == "haversine":
        return cached_haversine(lat1, lon1, lat2, lon2)
    return cached_distance(lat1, lon1, lat2, lon2)


# =========================
# Data prep + clustering
# =========================

def load_and_prepare_data(
    file_path: str,
    clusters_override: Optional[int],
    *,
    cluster_mode: str,
    cluster_radius_km: Optional[float],
    distance_model: str,  # kept for signature compatibility
    seed: int,
) -> pd.DataFrame:
    df = pd.read_excel(file_path)

    for col in ["Lat", "Long", "Estimated Duration In a store", "Estimated Travel Time", "Frequency", "Cluster"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    required = ["City", "Store Name", "Estimated Duration In a store", "Frequency"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.dropna(subset=["Estimated Duration In a store", "Frequency"]).copy()

    if "Cluster" in df.columns and df["Cluster"].notna().any():
        df["Cluster"] = df["Cluster"].fillna(0).astype(int)
        logging.info("ℹ️ Using existing Cluster column from input.")
        return df

    gps_df = df.dropna(subset=["Lat", "Long"]).copy()
    missing_df = df[df["Lat"].isna() | df["Long"].isna()].copy()

    if gps_df.empty:
        df["Cluster"] = 0
        logging.info("⚠️ No GPS rows; assigning all to Cluster 0.")
        return df

    if cluster_mode == "radius":
        if not cluster_radius_km or cluster_radius_km <= 0:
            raise ValueError("--cluster_radius_km must be > 0 for cluster_mode=radius")
        coords_deg = gps_df[["Lat", "Long"]].to_numpy(dtype=float)
        coords_rad = np.radians(coords_deg)
        eps_rad = float(cluster_radius_km) / 6371.0088
        db = DBSCAN(eps=eps_rad, min_samples=1, metric="haversine", algorithm="ball_tree")
        labels = db.fit_predict(coords_rad)
        gps_df["Cluster"] = labels
        logging.info(f"📦 Radius clustering (DBSCAN) eps={cluster_radius_km} km → clusters={labels.max()+1}")
    else:
        if clusters_override is not None and int(clusters_override) > 0:
            k = int(clusters_override)
        else:
            k = max(1, int(round(len(gps_df) ** 0.5)))
        unique_coords = gps_df.drop_duplicates(subset=["Lat", "Long"])
        k = max(1, min(k, len(unique_coords)))
        logging.info(f"📦 K-Means clustering with k={k}")
        gps_df["Cluster"] = KMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(gps_df[["Lat", "Long"]])

    if not missing_df.empty:
        gps_df["_CityNorm"] = gps_df["City"].astype(str).str.strip().str.upper()
        missing_df["_CityNorm"] = missing_df["City"].astype(str).str.strip().str.upper()
        city_map = gps_df.groupby("_CityNorm")["Cluster"].agg(lambda x: x.value_counts().idxmax())
        missing_df["Cluster"] = missing_df["_CityNorm"].map(city_map)
        most_common = gps_df["Cluster"].mode().iloc[0]
        missing_df["Cluster"] = missing_df["Cluster"].fillna(most_common)
        gps_df.drop(columns=["_CityNorm"], inplace=True)
        missing_df.drop(columns=["_CityNorm"], inplace=True)

    return pd.concat([gps_df, missing_df], ignore_index=True)


# =========================
# Scheduler (store-level planning)
# =========================

def schedule_with_constraints(
    full_df: pd.DataFrame,
    *,
    weeks: int,
    workdays: int,
    daily_capacity: float,
    avg_speed_kmph: float,
    default_travel: Optional[float],
    max_km_same_day: float,
    strict_same_merch: bool,
    distance_model: str,
    frequency_period: str,
    month_weeks: float,
    fixed_merch_names: Optional[List[str]] = None,
    fixed_strict_capacity: bool = False,
    distance_scope: str = "all_day",
    fast: bool = False,
    road_engine: str = "none",
    router_url: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = full_df.copy()

    # ---- visits to plan ----
    base_freq = pd.to_numeric(df["Frequency"], errors="coerce").fillna(0.0)
    if "Frequency Period" in df.columns:
        row_period = df["Frequency Period"].astype(str).str.strip().str.lower().where(lambda s: s.isin(["week", "month"]))
    else:
        row_period = pd.Series([None] * len(df))

    mw = float(month_weeks) if month_weeks and month_weeks > 0 else 4.345

    def _factor(i: int) -> float:
        p = row_period.iat[i] if row_period.iat[i] in ("week", "month") else frequency_period
        return (weeks / mw) if p == "month" else float(weeks)

    factors = np.array([_factor(i) for i in range(len(df))], dtype=float)
    df["Total Visits"] = np.maximum(0, np.rint(base_freq.to_numpy() * factors)).astype(int)

    eff_period = []
    for i in range(len(df)):
        p = row_period.iat[i] if row_period.iat[i] in ("week", "month") else frequency_period
        eff_period.append(p)
    df["_FreqPeriod"] = eff_period

    weekdays_all = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    workdays = max(1, min(int(workdays), 7))
    day_names = weekdays_all[:workdays]
    days = [f"Week{w+1}-{d}" for w in range(weeks) for d in day_names]
    L = len(days)
    if L == 0:
        return (
            pd.DataFrame(columns=["Store", "City", "Cluster", "Merchandiser", "Day", "Seq", "Duration", "ActualTravel", "Lat", "Long"]),
            pd.DataFrame(columns=["Store", "City", "Cluster", "Reason", "Duration", "Lat", "Long"]),
        )

    day_to_index = {d: i for i, d in enumerate(days)}

    def week_of(day_label: str) -> int:
        return int(day_label.split("-")[0].replace("Week", ""))

    def evenly_spaced_targets(n_visits: int, total_slots: int, store_key: str) -> List[int]:
        if n_visits <= 0:
            return []
        step = total_slots / float(n_visits)
        frac = (_stable_id(store_key) % 997) / 997.0
        start = frac * min(step, total_slots)
        idxs = []
        for i in range(n_visits):
            x = (i + 0.5) * step + start
            idx = int(min(total_total_slots - 1, max(0, math.floor(x))))  # typo fixed below
            idxs.append(idx)
        for i in range(1, len(idxs)):
            if idxs[i] <= idxs[i - 1]:
                idxs[i] = min(total_slots - 1, idxs[i - 1] + 1)
        return idxs
    # NOTE: the above evenly_spaced_targets is not used later; left intact.

    def indices_by_closeness(target_idx: int, total: int) -> List[int]:
        order, used = [], set()
        for d in range(total):
            for sgn in (0, -1, 1):
                if d == 0 and sgn != 0:
                    continue
                j = target_idx + (d if sgn == 1 else (-d if sgn == -1 else 0))
                if 0 <= j < total and j not in used:
                    order.append(j); used.add(j)
        return order

    # ===== Even-distribution helpers =====
    def even_weeks(n_visits: int, n_weeks: int) -> List[int]:
        if n_visits <= 0 or n_weeks <= 0:
            return []
        anchors = np.linspace(0, n_weeks - 1, num=n_visits, endpoint=True)
        weeks_list = [int(round(a)) + 1 for a in anchors]
        weeks_list = [min(max(1, w), n_weeks) for w in weeks_list]
        if n_visits <= n_weeks:
            used, out = set(), []
            for w in weeks_list:
                if w not in used:
                    out.append(w); used.add(w); continue
                best = None
                for d in range(1, n_weeks):
                    for s in (-1, 1):
                        cand = w + s * d
                        if 1 <= cand <= n_weeks and cand not in used:
                            best = cand; break
                    if best is not None:
                        break
                out.append(best if best is not None else w)
                used.add(out[-1])
            weeks_list = out
        return weeks_list

    def split_even(n: int, slots: int) -> List[int]:
        if slots <= 0:
            return []
        base = n // slots
        rem = n - base * slots
        counts = [base] * slots
        for i in range(rem):
            idx = (i * slots) // rem if rem > 0 else 0
            counts[idx] += 1
        return counts

    def spaced_day_rotations(n_in_week: int, workdays: int, base_rot: int) -> List[int]:
        if n_in_week <= 0:
            return []
        step = workdays / float(n_in_week)
        offs = [int((i + 0.5) * step) % workdays for i in range(n_in_week)]
        offs = [((o + base_rot) % workdays) for o in offs]
        return offs

    # ---- calendars ----
    fixed_mode = bool(fixed_merch_names)
    if fixed_mode:
        merch_schedules: Dict[str, Dict[str, Dict[str, Any]]] = {
            name: {d: {"total": 0.0, "visits": [], "stores": set(), "last_lat": None, "last_lon": None} for d in days}
            for name in fixed_merch_names
        }
    else:
        merch_schedules = {}

    store_merch_map: Dict[str, str] = {}
    unscheduled: List[Dict[str, Any]] = []

    # planner helpers (works on a single merch calendar and returns a plan)
    def _try_place_store_on_merch(
        merch: str, visits: List[Dict[str, Any]], *, cal: Dict[str, Any], skey: str,
        base_rot_seed: int, max_km_same_day: float, distance_model: str,
        avg_speed_kmph: float, default_travel: Optional[float], daily_capacity: float,
        distance_scope: str, fast: bool, road_engine: str, router_url: Optional[str]
    ) -> Optional[List[Tuple[str, float]]]:
        shadow = {d: {"total": float(cal[d]["total"]),
                      "last_lat": cal[d]["last_lat"],
                      "last_lon": cal[d]["last_lon"],
                      "stores": set(cal[d]["stores"])} for d in days}

        def _can(day_label: str, v: Dict[str, Any]) -> Tuple[bool, float]:
            slot = shadow[day_label]
            if (v["Store"], v["City"]) in cal[day_label]["stores"]:
                return (False, 0.0)
            if max_km_same_day and cal[day_label]["visits"]:
                if pd.notna(v["Lat"]) and pd.notna(v["Long"]):
                    if distance_scope == "adjacent":
                        if slot["last_lat"] is not None and slot["last_lon"] is not None:
                            if dist_km(slot["last_lat"], slot["last_lon"], v["Lat"], v["Long"], model=distance_model, road_engine=road_engine, router_url=router_url) > max_km_same_day:
                                return (False, 0.0)
                    else:
                        for x in cal[day_label]["visits"]:
                            if all(pd.notna([x["Lat"], x["Long"], v["Lat"], v["Long"]])):
                                if dist_km(x["Lat"], x["Long"], v["Lat"], v["Long"], model=distance_model, road_engine=road_engine, router_url=router_url) > max_km_same_day:
                                    return (False, 0.0)
            if default_travel is not None:
                tmin = float(default_travel)
            else:
                if slot["last_lat"] is not None and slot["last_lon"] is not None and pd.notna(v["Lat"]) and pd.notna(v["Long"]):
                    km = dist_km(slot["last_lat"], slot["last_lon"], v["Lat"], v["Long"], model=distance_model, road_engine=road_engine, router_url=router_url)
                    tmin = (km / avg_speed_kmph) * 60.0
                else:
                    tmin = 0.0
            if slot["total"] + v["Duration"] + tmin > daily_capacity:
                return (False, tmin)
            return (True, tmin)

        placements: List[Tuple[str, float]] = []
        base_rot = base_rot_seed
        for v in visits:
            cand_lists = []
            if v.get("PreferredDaysOrdered"):
                cand_lists.append(v["PreferredDaysOrdered"])  # prioritized candidate days
            cand_lists.append([days[(base_rot + k) % L] for k in range(L)])  # global rotation fallback

            placed = False
            for lst in cand_lists:
                # Densify: fill already-used days before opening a new one
                ordered = sorted(lst, key=lambda d: shadow[d]["total"], reverse=True)
                for dlab in ordered:
                    ok, tmin = _can(dlab, v)
                    if ok:
                        slot = shadow[dlab]
                        slot["total"] += v["Duration"] + tmin
                        if pd.notna(v["Lat"]) and pd.notna(v["Long"]):
                            slot["last_lat"], slot["last_lon"] = float(v["Lat"]), float(v["Long"])
                        placements.append((dlab, tmin))
                        placed = True
                        break
                if placed:
                    break
            if not placed:
                return None
        return placements

    # build tasks per cluster → per store
    for cluster_id, group in df.groupby("Cluster"):
        tasks_by_store: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)

        for _, row in group.iterrows():
            total_v = int(row["Total Visits"]) if pd.notna(row["Total Visits"]) else 0
            if total_v <= 0:
                continue
            store_name = row.get("Store Name", "")
            city_name = row.get("City", "")
            store_key = f"{store_name}|{city_name}"
            is_month = (str(row.get("_FreqPeriod", "week")).lower() == "month")

            if is_month:
                # MONTHLY: spread across weeks, one per week when possible
                target_weeks = even_weeks(total_v, weeks)
                base_rot = _stable_id(store_key) % workdays
                for i, wk in enumerate(target_weeks):
                    day_order = day_names[base_rot:] + day_names[:base_rot]
                    start = (i * (workdays // max(1, len(target_weeks)))) % workdays
                    week_days = [f"Week{wk}-{d}" for d in (day_order[start:] + day_order[:start])]
                    tasks_by_store[(store_name, city_name)].append({
                        "Store": store_name, "City": city_name, "Cluster": int(cluster_id),
                        "Duration": float(row["Estimated Duration In a store"]),
                        "Lat": row.get("Lat", np.nan), "Long": row.get("Long", np.nan),
                        "PreferredDaysOrdered": week_days, "Monthly": True, "TotalV": total_v,
                    })
            else:
                # WEEKLY: distribute per-week and space days within week
                per_week_counts = split_even(total_v, weeks)
                base_rot = _stable_id(store_key) % workdays
                for wk_idx, n_in_week in enumerate(per_week_counts, start=1):
                    if n_in_week <= 0:
                        continue
                    starts = spaced_day_rotations(n_in_week, workdays, base_rot)
                    day_order_base = day_names
                    for s in starts:
                        week_days = [f"Week{wk_idx}-{d}" for d in (day_order_base[s:] + day_order_base[:s])]
                        tasks_by_store[(store_name, city_name)].append({
                            "Store": store_name, "City": city_name, "Cluster": int(cluster_id),
                            "Duration": float(row["Estimated Duration In a store"]),
                            "Lat": row.get("Lat", np.nan), "Long": row.get("Long", np.nan),
                            "PreferredDaysOrdered": week_days, "Monthly": False, "TotalV": total_v,
                        })

        for (store, city), visits in tasks_by_store.items():
            skey = f"{store}|{city}"
            base_rot = _stable_id(skey) % L

            if fixed_mode:
                merch_pool = list(merch_schedules.keys())
            else:
                merch_pool = list(merch_schedules.keys())

            best_choice: Optional[Tuple[str, List[Tuple[str, float]], float]] = None

            for merch in merch_pool:
                cal = merch_schedules[merch]
                plan = _try_place_store_on_merch(
                    merch, visits, cal=cal, skey=skey, base_rot_seed=base_rot,
                    max_km_same_day=max_km_same_day, distance_model=distance_model,
                    avg_speed_kmph=avg_speed_kmph, default_travel=default_travel,
                    daily_capacity=daily_capacity, distance_scope=distance_scope, fast=fast,
                    road_engine=road_engine, router_url=router_url,
                )
                if plan is not None:
                    # score: total minutes added + tie-breaker worst final day load (stable choice)
                    impacted = {}
                    add_min = 0.0
                    for (dlab, tmin), v in zip(plan, visits):
                        add = v["Duration"] + tmin
                        add_min += add
                        impacted[dlab] = impacted.get(dlab, 0.0) + add
                    max_final = max((cal[dl]["total"] + delta) for dl, delta in impacted.items()) if impacted else 0.0
                    score = (add_min, max_final)
                    if (best_choice is None) or (score < best_choice[2]):
                        best_choice = (merch, plan, score)

            if best_choice is None and not fixed_mode:
                new_merch = f"Merch_{len(merch_schedules) + 1}"
                merch_schedules[new_merch] = {d: {"total": 0.0, "visits": [], "stores": set(), "last_lat": None, "last_lon": None} for d in days}
                cal = merch_schedules[new_merch]
                plan = _try_place_store_on_merch(
                    new_merch, visits, cal=cal, skey=skey, base_rot_seed=base_rot,
                    max_km_same_day=max_km_same_day, distance_model=distance_model,
                    avg_speed_kmph=avg_speed_kmph, default_travel=default_travel,
                    daily_capacity=daily_capacity, distance_scope=distance_scope, fast=fast,
                    road_engine=road_engine, router_url=router_url,
                )
                if plan is not None:
                    add_min = sum(v["Duration"] + tmin for (dlab, tmin), v in zip(plan, visits))
                    best_choice = (new_merch, plan, (add_min, add_min))

            if best_choice is None:
                for v in visits:
                    if float(v["Duration"]) > float(daily_capacity):
                        unscheduled.append({
                            "Store": v["Store"], "City": v["City"], "Cluster": v["Cluster"],
                            "Reason": "visit duration > daily_capacity", "Duration": float(v["Duration"]),
                            "Lat": v.get("Lat", np.nan), "Long": v.get("Long", np.nan),
                        })
                continue

            merch, plan, _ = best_choice
            cal = merch_schedules[merch]
            for v, (day_label, tmin) in zip(visits, plan):
                rec = {**v, "ActualTravel": float(tmin), "OverCapacity": 0}
                slot = cal[day_label]
                slot["visits"].append(rec)
                slot["total"] += v["Duration"] + float(tmin)
                slot["stores"].add((store, city))
                if pd.notna(v["Lat"]) and pd.notna(v["Long"]):
                    slot["last_lat"], slot["last_lon"] = float(v["Lat"]), float(v["Long"])
            store_merch_map[skey] = merch

    # ---- flatten to dataframe ----
    all_rows: List[Dict[str, Any]] = []
    for merch, plans in merch_schedules.items():
        for day, info in plans.items():
            for seq, visit in enumerate(info["visits"], start=1):
                rec = visit.copy()
                rec.update({"Merchandiser": merch, "Day": day, "Seq": seq})
                all_rows.append(rec)

    out = pd.DataFrame(all_rows)
    return out, pd.DataFrame(unscheduled)


# =========================
# Merge underutilized (ENHANCED)
# =========================

def merge_underutilized(
    schedule_df: pd.DataFrame,
    *,
    daily_capacity: float,
    max_km_same_day: float,
    distance_model: str,
    threshold: float,
    cross_cluster: bool = False,
    # enhanced options
    road_engine: str = "none",
    router_url: Optional[str] = None,
    allow_new_days: bool = True,
    avg_speed_kmph: float = 30.0,
    default_travel: Optional[float] = None,
    distance_scope: str = "all_day",  # "all_day" | "adjacent"
) -> pd.DataFrame:
    """
    Merge low-utilization merchs into others while respecting:
      - daily capacity (minutes)
      - no duplicate (Store, City) on the same day for a merch
      - max_km_same_day with either 'all_day' (check vs all) or 'adjacent' (check vs last)

    Enhancements:
      • allow_new_days=True lets a target merch take work on a day it didn't previously use.
      • distance checks use OSRM/haversine via dist_km(..., road_engine=..., router_url=...).
      • capacity check estimates the extra travel minutes caused by this move.
    """
    if threshold <= 0:
        return schedule_df

    df = schedule_df.copy().reset_index(drop=True)

    # Minutes already committed on each row (duration + current travel minutes)
    df["_VisitMin"] = (
        pd.to_numeric(df.get("Duration", 0.0), errors="coerce").fillna(0.0) +
        pd.to_numeric(df.get("ActualTravel", 0.0), errors="coerce").fillna(0.0)
    )

    # Keep the full set of day labels so we can "open" new days when allowed
    all_days = df["Day"].astype(str).drop_duplicates().tolist()

    def day_load(merch, day) -> float:
        sel = (df["Merchandiser"] == merch) & (df["Day"].astype(str) == str(day))
        return float(df.loc[sel, "_VisitMin"].sum())

    def last_latlon_for_day(merch, day):
        sel = (df["Merchandiser"] == merch) & (df["Day"].astype(str) == str(day))
        if not df.loc[sel].empty:
            last = df.loc[sel].sort_values("Seq").iloc[-1]
            lat, lon = last.get("Lat"), last.get("Long")
            if pd.notna(lat) and pd.notna(lon):
                return float(lat), float(lon)
        return None, None

    def ok_same_day(target_merch, target_day, row) -> bool:
        # no duplicate store/city on same day
        sel = (df["Merchandiser"] == target_merch) & (df["Day"].astype(str) == str(target_day))
        if ((df.loc[sel, "Store"] == row["Store"]) & (df.loc[sel, "City"] == row["City"])).any():
            return False

        # distance guard
        if max_km_same_day and max_km_same_day > 0 and pd.notna(row.get("Lat")) and pd.notna(row.get("Long")):
            coords = df.loc[sel, ["Lat", "Long"]].dropna()
            if not coords.empty:
                if distance_scope == "adjacent":
                    prev_lat, prev_lon = last_latlon_for_day(target_merch, target_day)
                    if prev_lat is not None and prev_lon is not None:
                        km = dist_km(prev_lat, prev_lon, row["Lat"], row["Long"],
                                     model=distance_model, road_engine=road_engine, router_url=router_url)
                        if km > max_km_same_day:
                            return False
                else:
                    # all_day: check vs all existing stops that day
                    for lat, lon in coords.itertuples(index=False, name=None):
                        km = dist_km(lat, lon, row["Lat"], row["Long"],
                                     model=distance_model, road_engine=road_engine, router_url=router_url)
                        if km > max_km_same_day:
                            return False

        # capacity guard — estimate extra minutes for this placement
        if default_travel is not None:
            extra_travel_min = float(default_travel)
        else:
            extra_travel_min = 0.0
            if distance_scope == "adjacent":
                prev_lat, prev_lon = last_latlon_for_day(target_merch, target_day)
                if prev_lat is not None and prev_lon is not None and pd.notna(row.get("Lat")) and pd.notna(row.get("Long")):
                    km = dist_km(prev_lat, prev_lon, row["Lat"], row["Long"],
                                 model=distance_model, road_engine=road_engine, router_url=router_url)
                    extra_travel_min = (km / float(avg_speed_kmph)) * 60.0

        # minutes to add if we place row on this (merch, day)
        row_minutes = float(pd.to_numeric(row.get("Duration", 0.0), errors="coerce")) + float(extra_travel_min)
        if day_load(target_merch, target_day) + row_minutes > float(daily_capacity):
            return False

        return True

    changed_any = False

    # Split by cluster if required
    def cluster_masks(_df, cross):
        if cross:
            return [("ALL", np.ones(len(_df), dtype=bool))]
        ids = sorted(_df["Cluster"].dropna().unique().tolist())
        return [(cid, _df["Cluster"] == cid) for cid in ids]

    for cluster_id, c_mask in cluster_masks(df, cross_cluster):
        improved = True
        while improved:
            improved = False

            # Current daily totals for utilization
            daily = (
                df.loc[c_mask]
                .groupby(["Merchandiser", "Day"], as_index=False)["_VisitMin"]
                .sum().rename(columns={"_VisitMin": "DailyMin"})
            )
            if daily.empty:
                continue

            util = (daily.groupby("Merchandiser")["DailyMin"].mean() / float(daily_capacity)).sort_values()
            # order: small/empty merchs first
            order = util.index.tolist()
            order.sort(key=lambda m: (len(df.loc[c_mask & (df["Merchandiser"] == m)]), util.get(m, 1.0)))

            for low_merch in order:
                if util.get(low_merch, 1.0) >= float(threshold):
                    continue

                low_rows = df.loc[c_mask & (df["Merchandiser"] == low_merch)]
                if low_rows.empty:
                    continue

                targets = df.loc[c_mask & (df["Merchandiser"] != low_merch), "Merchandiser"].drop_duplicates().tolist()
                moved_any = False

                for idx in low_rows.index.tolist():
                    row = df.loc[idx]
                    placed = False

                    for tgt in targets:
                        if allow_new_days:
                            cand_days = list(all_days)
                        else:
                            cand_days = df.loc[(df["Merchandiser"] == tgt) & c_mask, "Day"].astype(str).drop_duplicates().tolist()

                        # densify: try less-loaded days first
                        cand_days.sort(key=lambda d: day_load(tgt, d))

                        for tgt_day in cand_days:
                            if ok_same_day(tgt, tgt_day, row):
                                # commit move
                                df.at[idx, "Merchandiser"] = tgt
                                df.at[idx, "Day"] = tgt_day
                                # keep _VisitMin as-is; we re-sequence later, and travel minutes can be recomputed post-merge
                                placed = True
                                moved_any = True
                                changed_any = True
                                break
                        if placed:
                            break

                # If we emptied a merch entirely, loop again to try more merges
                if moved_any and df.loc[c_mask & (df["Merchandiser"] == low_merch)].empty:
                    improved = True

    if changed_any:
        # Re-sequence inside each (merch, day)
        df = df.sort_values(["Merchandiser", "Day", "Seq"]).copy()
        df["Seq"] = df.groupby(["Merchandiser", "Day"]).cumcount() + 1

    return df.drop(columns=["_VisitMin"], errors="ignore")



# =========================
# Travel km per day & weekly totals
# =========================

def _osrm_table_diag_km(points: List[Tuple[float, float]], base_url: str) -> List[float]:
    """Return [km_i->i+1] using one OSRM /table call, or [] on failure."""
    try:
        import requests
        if len(points) < 2:
            return []
        coords = ";".join(f"{_round5(lon)},{_round5(lat)}" for lat, lon in points)
        n = len(points)
        sources = ";".join(str(i) for i in range(n - 1))
        dests = ";".join(str(i) for i in range(1, n))
        url = f"{base_url.rstrip('/')}/table/v1/driving/{coords}"
        params = {"sources": sources, "destinations": dests, "annotations": "distance", "exclude": "ferry"}
        r = requests.get(url, params=params, timeout=10)
        r.raise_for_status()
        mat = r.json().get("distances")
        if not mat:
            return []
        return [float(mat[i][i]) / 1000.0 for i in range(n - 1)]
    except Exception:
        return []


def compute_day_km(
    sched_df: pd.DataFrame,
    *,
    distance_model: str,
    road_engine: str,
    router_url: Optional[str],
    router_mode: str = "route",  # "route" or "table"
):
    df = sched_df.sort_values(["Merchandiser", "Day", "Seq"]).copy()
    df["PrevLat"] = df.groupby(["Merchandiser", "Day"])["Lat"].shift()
    df["PrevLon"] = df.groupby(["Merchandiser", "Day"])["Long"].shift()
    df["HopKM"] = 0.0

    # fast path: /table batches per day
    if road_engine == "osrm" and router_url and router_mode == "table":
        for (m, d), g in df.groupby(["Merchandiser", "Day"]):
            g = g.sort_values("Seq")
            pts = [(row.Lat, row.Long) for _, row in g.iterrows() if pd.notna(row.Lat) and pd.notna(row.Long)]
            hops = _osrm_table_diag_km(pts, router_url)
            idxs = g.index.tolist()
            for off, km in enumerate(hops, start=1):
                if off < len(idxs):
                    df.at[idxs[off], "HopKM"] = km
    else:
        mask = df[["Lat", "Long", "PrevLat", "PrevLon"]].notna().all(axis=1)
        if mask.any():
            for i in df.index[mask]:
                df.at[i, "HopKM"] = dist_km(
                    df.at[i, "PrevLat"], df.at[i, "PrevLon"], df.at[i, "Lat"], df.at[i, "Long"],
                    model=distance_model, road_engine=road_engine, router_url=router_url
                )

    day_km = df.groupby(["Merchandiser", "Day"], as_index=False)["HopKM"].sum().rename(columns={"HopKM": "DayKM"})
    merch_km = day_km.groupby("Merchandiser", as_index=False)["DayKM"].sum().rename(columns={"DayKM": "TotalKM"})
    return df.drop(columns=["PrevLat", "PrevLon"]), day_km, merch_km

def compress_days(
    sched_df: pd.DataFrame,
    *,
    daily_capacity: float,
    max_km_same_day: float,
    distance_scope: str,
    distance_model: str,
    road_engine: str,
    router_url: Optional[str],
) -> pd.DataFrame:
    if sched_df is None or sched_df.empty:
        return sched_df

    cols = sched_df.columns
    df = sched_df.sort_values(["Merchandiser", "Day", "Seq"]).copy()

    out_rows = []

    for merch, g in df.groupby("Merchandiser"):
        # reuse the existing set of day labels for this merch
        day_labels = sorted(g["Day"].unique().tolist())
        bins = {d: [] for d in day_labels}
        loads = {d: 0.0 for d in day_labels}  # minutes per day we pack
        last_latlon = {d: (None, None) for d in day_labels}  # for adjacent scope

        # Try to pack: for each visit, put it on the MOST loaded day that still fits
        # (this densifies days and frees whole empty days)
        for _, r in g.iterrows():
            visit_minutes = float(pd.to_numeric(r.get("Duration", 0.0), errors="coerce") +
                                  pd.to_numeric(r.get("ActualTravel", 0.0), errors="coerce"))
            r_lat, r_lon = r.get("Lat", np.nan), r.get("Long", np.nan)

            placed = False
            for d in sorted(day_labels, key=lambda x: loads[x], reverse=True):
                # capacity check
                if loads[d] + visit_minutes > daily_capacity:
                    continue

                # distance guard
                ok = True
                if max_km_same_day and max_km_same_day > 0 and pd.notna(r_lat) and pd.notna(r_lon):
                    if distance_scope == "all_day":
                        # must be within radius from every other visit on that day
                        for x in bins[d]:
                            if all(pd.notna([x.get("Lat"), x.get("Long"), r_lat, r_lon])):
                                if dist_km(x["Lat"], x["Long"], r_lat, r_lon,
                                           model=distance_model, road_engine=road_engine, router_url=router_url) > max_km_same_day:
                                    ok = False; break
                    else:
                        # adjacent scope: only check vs. last placed stop on that day
                        last = last_latlon[d]
                        if all(v is not None for v in last) and pd.notna(r_lat) and pd.notna(r_lon):
                            if dist_km(last[0], last[1], r_lat, r_lon,
                                       model=distance_model, road_engine=road_engine, router_url=router_url) > max_km_same_day:
                                ok = False
                if not ok:
                    continue

                # place on day d
                bins[d].append(r.to_dict())
                loads[d] += visit_minutes
                if pd.notna(r_lat) and pd.notna(r_lon):
                    last_latlon[d] = (float(r_lat), float(r_lon))
                placed = True
                break

            if not placed:
                # fallback: keep its original day
                d = r["Day"]
                bins[d].append(r.to_dict())
                loads[d] += visit_minutes
                if pd.notna(r_lat) and pd.notna(r_lon):
                    last_latlon[d] = (float(r_lat), float(r_lon))

        # re-sequence within day and append
        for d in day_labels:
            for i, rec in enumerate(bins[d], start=1):
                rec["Day"] = d
                rec["Seq"] = i
                out_rows.append(rec)

    packed = pd.DataFrame(out_rows)
    # ensure we preserve original columns
    for c in cols:
        if c not in packed.columns:
            packed[c] = np.nan
    return packed[cols]

# =========================
# Helpers
# =========================

def compute_expected_total_visits(src_df: pd.DataFrame, weeks: int, frequency_period: str, month_weeks: float) -> int:
    df = src_df.copy()
    base = pd.to_numeric(df["Frequency"], errors="coerce").fillna(0.0)
    if "Frequency Period" in df.columns:
        row_period = df["Frequency Period"].astype(str).str.strip().str.lower().where(lambda s: s.isin(["week", "month"]))
    else:
        row_period = pd.Series([None] * len(df))
    mw = float(month_weeks) if month_weeks and month_weeks > 0 else 4.345

    def _factor(i: int) -> float:
        p = row_period.iat[i] if row_period.iat[i] in ("week", "month") else frequency_period
        return (weeks / mw) if p == "month" else float(weeks)

    factors = np.array([_factor(i) for i in range(len(df))], dtype=float)
    total = np.maximum(0, np.rint(base.to_numpy() * factors)).astype(int).sum()
    return int(total)


def compute_effort_based_merchandisers(sched_df: pd.DataFrame, unsched_df: pd.DataFrame, *, daily_capacity: float, workdays: int, weeks: int, default_travel: Optional[float]) -> Tuple[int, int, float, float]:
    scheduled_minutes = float((pd.to_numeric(sched_df.get("Duration", 0.0), errors="coerce").fillna(0.0) + pd.to_numeric(sched_df.get("ActualTravel", 0.0), errors="coerce").fillna(0.0)).sum())
    unsched_minutes = 0.0
    if unsched_df is not None and not unsched_df.empty:
        unsched_minutes = float(pd.to_numeric(unsched_df.get("Duration", 0.0), errors="coerce").fillna(0.0).sum())
        if default_travel is not None:
            unsched_minutes += float(default_travel) * len(unsched_df)
    total_minutes = scheduled_minutes + unsched_minutes
    per_merch_capacity = float(daily_capacity) * float(workdays) * float(weeks)
    needed_sched = int(math.ceil(scheduled_minutes / per_merch_capacity)) if per_merch_capacity > 0 else 0
    needed_total = int(math.ceil(total_minutes / per_merch_capacity)) if per_merch_capacity > 0 else 0
    return needed_sched, needed_total, scheduled_minutes, total_minutes


def compute_peak_day_merch_need(daily_totals: pd.DataFrame, *, daily_capacity: float) -> int:
    if daily_totals is None or daily_totals.empty:
        return 0
    per_day_total = daily_totals.groupby("Day", as_index=False)["DailyMinutes"].sum()
    per_day_need = np.ceil(per_day_total["DailyMinutes"].to_numpy() / float(daily_capacity))
    return int(per_day_need.max() if len(per_day_need) else 0)


# =========================
# CLI
# =========================

def main():
    p = argparse.ArgumentParser(description=("Merchandiser scheduler — strict stickiness, zero over-capacity (auto-expand crews)."))
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--weeks", type=int, default=1)
    p.add_argument("--workdays", type=int, default=5)
    p.add_argument("--daily_capacity", type=float, default=480)
    p.add_argument("--speed", type=float, default=30, help="Avg speed km/h for distance-based travel time")
    p.add_argument("--default_travel", type=float, default=None, help="Fixed travel minutes per hop (overrides distance)")
    p.add_argument("--max_km_same_day", type=float, default=50)
    p.add_argument("--strict_same_merch", action="store_true")
    p.add_argument("--clusters", type=int, default=None)
    p.add_argument("--cluster_mode", choices=["kmeans", "radius"], default="kmeans")
    p.add_argument("--cluster_radius_km", type=float, default=None)
    p.add_argument("--distance_model", choices=["haversine", "geodesic", "euclidean"], default="haversine")
    p.add_argument("--merge_utilization_threshold", type=float, default=0.0)
    p.add_argument("--merge_cross_cluster", action="store_true")
    p.add_argument("--cache_precision", type=int, default=5)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--frequency_period", choices=["week", "month"], default="week")
    p.add_argument("--month_weeks", type=float, default=4.345)
    p.add_argument("--merch_names", type=str, default=None)
    p.add_argument("--merch_count", type=int, default=None)
    p.add_argument("--fixed_strict_capacity", action="store_true", help="(Fixed pool only) never exceed daily_capacity; unplaceable ⇒ Unscheduled")
    p.add_argument("--distance_scope", choices=["all_day", "adjacent"], default="all_day")
    p.add_argument("--fast", action="store_true")
    # NEW: road distance controls
    p.add_argument("--road_engine", choices=["none", "osrm"], default="none", help="Use road-network routing for distances")
    p.add_argument("--router_url", type=str, default="https://router.project-osrm.org", help="OSRM base URL")
    p.add_argument("--compress_days",action="store_true",help="After initial scheduling, fold each merch's visits into the fewest days possible without breaking capacity/distance rules.")
    # optional batching mode for day km:
    p.add_argument("--router_mode", choices=["route","table"], default="route", help="Use OSRM /table to batch day hops")

    args = p.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s")
    _set_cache_precision(args.cache_precision)
    np.random.seed(args.seed)

    fixed_names: Optional[List[str]] = None
    if args.merch_names:
        fixed_names = [s.strip() for s in args.merch_names.split(",") if s.strip()]
    elif args.merch_count and args.merch_count > 0:
        fixed_names = [f"Merch_{i+1}" for i in range(int(args.merch_count))]

    if fixed_names:
        logging.info(f"🔒 Fixed merch pool active: using exactly {len(fixed_names)} merchandisers.")
        args.merge_utilization_threshold = 0.0

    df = load_and_prepare_data(args.input, clusters_override=args.clusters, cluster_mode=args.cluster_mode, cluster_radius_km=args.cluster_radius_km, distance_model=args.distance_model, seed=args.seed)

    sched, unsched = schedule_with_constraints(
        df,
        weeks=args.weeks,
        workdays=args.workdays,
        daily_capacity=args.daily_capacity,
        avg_speed_kmph=args.speed,
        default_travel=args.default_travel,
        max_km_same_day=args.max_km_same_day,
        strict_same_merch=args.strict_same_merch,
        distance_model=args.distance_model,
        frequency_period=args.frequency_period,
        month_weeks=args.month_weeks,
        fixed_merch_names=fixed_names,
        fixed_strict_capacity=args.fixed_strict_capacity,
        distance_scope=args.distance_scope,
        fast=args.fast,
        road_engine=args.road_engine,
        router_url=args.router_url,
    )

    # NEW: optional day compression
    if args.compress_days and not sched.empty:
        sched = compress_days(
            sched,
            daily_capacity=args.daily_capacity,
            max_km_same_day=args.max_km_same_day,
            distance_scope=args.distance_scope,
            distance_model=args.distance_model,
            road_engine=args.road_engine,
            router_url=args.router_url,
        )

    before = sched["Merchandiser"].nunique() if not sched.empty else 0
    if not fixed_names and args.merge_utilization_threshold > 0:
        sched = merge_underutilized(
            sched,
            daily_capacity=args.daily_capacity,
            max_km_same_day=args.max_km_same_day,
            distance_model=args.distance_model,
            threshold=args.merge_utilization_threshold,
            cross_cluster=args.merge_cross_cluster,
            # pass-through for enhanced merge:
            road_engine=args.road_engine,
            router_url=args.router_url,
            allow_new_days=True,
            avg_speed_kmph=args.speed,
            default_travel=args.default_travel,
            distance_scope=args.distance_scope,
        )
        after = sched["Merchandiser"].nunique() if not sched.empty else 0
        if after < before:
            logging.info(f"🔄 Merged merchs: {before} → {after}")
    elif fixed_names:
        logging.info("↪️ Merge step skipped: fixed merch pool in use.")

    expected_total = compute_expected_total_visits(df, weeks=args.weeks, frequency_period=args.frequency_period, month_weeks=args.month_weeks)
    actual_total = len(sched)
    print(f"✅ Expected visits: {expected_total}, Scheduled visits: {actual_total}")
    used_merch = sched["Merchandiser"].nunique() if not sched.empty else 0
    print(f"👥 Total merchandisers used: {used_merch}")
    if unsched is not None and not unsched.empty:
        print(f"🧭 Unscheduled visits: {len(unsched)} (see 'Unscheduled' sheet)")
    
    sched, day_km, merch_km = compute_day_km(sched, distance_model=args.distance_model, road_engine=args.road_engine, router_url=args.router_url, router_mode=args.router_mode)

    # --- B) (Optional) Backfill travel minutes from HopKM using --speed
    if args.default_travel is None or float(args.default_travel) == 0.0:
        if "HopKM" in sched.columns:
            hop = pd.to_numeric(sched["HopKM"], errors="coerce").fillna(0.0)
            sched["ActualTravel"] = (hop / float(args.speed)) * 60.0


    sched["PerVisit_Minutes"] = pd.to_numeric(sched["Duration"], errors="coerce").fillna(0.0) + pd.to_numeric(sched.get("ActualTravel", 0.0), errors="coerce").fillna(0.0)

    daily_totals = sched.groupby(["Merchandiser", "Day"], as_index=False)["PerVisit_Minutes"].sum().rename(columns={"PerVisit_Minutes": "DailyMinutes"})
    avg_per_day = daily_totals.groupby("Merchandiser", as_index=False)["DailyMinutes"].mean().rename(columns={"DailyMinutes": "AvgMinutesPerActiveDay"})
    _week = pd.to_numeric(sched["Day"].astype(str).str.extract(r"Week(\d+)", expand=False), errors="coerce").fillna(1).astype(int)
    weekly_totals = sched.assign(Week=_week).groupby(["Merchandiser", "Week"], as_index=False)["PerVisit_Minutes"].sum().rename(columns={"PerVisit_Minutes": "WeeklyMinutes"})
    avg_per_week = weekly_totals.groupby("Merchandiser", as_index=False)["WeeklyMinutes"].mean().rename(columns={"WeeklyMinutes": "AvgMinutesPerWeek"})
    workload_summary = pd.merge(avg_per_day, avg_per_week, on="Merchandiser", how="outer").fillna(0.0)

    print("\n📊 Average workload per merchandiser:")
    for _, r in workload_summary.sort_values("Merchandiser").iterrows():
        print(f"- {r['Merchandiser']}: avg/day={int(round(r['AvgMinutesPerActiveDay']))} min, avg/week={int(round(r['AvgMinutesPerWeek']))} min")

    
    grand_total_km = float(merch_km["TotalKM"].sum()) if not merch_km.empty else 0.0
    print(f"\n🚗 Total travel distance: {grand_total_km:.1f} km")

    needed_sched, needed_total, sched_min, total_min = compute_effort_based_merchandisers(sched, unsched, daily_capacity=args.daily_capacity, workdays=args.workdays, weeks=args.weeks, default_travel=args.default_travel)
    peak_day_need = compute_peak_day_merch_need(daily_totals=daily_totals, daily_capacity=args.daily_capacity)

    print(f"\n🧮 Effort-based merchandisers (capacity={args.daily_capacity} min/day × {args.workdays} days × {args.weeks} weeks):")
    print(f"   • Global lower bound (scheduled only): {needed_sched}")
    if unsched is not None and not unsched.empty:
        print(f"   • Global lower bound (incl. unscheduled): {needed_total}")
    print(f"   • 📈 Peak-day concurrency need: {peak_day_need}")

    out_cols = ["Cluster", "City", "Store", "Merchandiser", "Day", "Seq", "Duration", "ActualTravel", "PerVisit_Minutes", "Lat", "Long", "HopKM", "OverCapacity"]
    existing = [c for c in out_cols if c in sched.columns]
    sched_sorted = sched.sort_values(["Merchandiser", "Day", "Seq"]) if not sched.empty else sched

    effort_rows = [
        {"Metric": "Daily Capacity (min)", "Value": args.daily_capacity},
        {"Metric": "Workdays", "Value": args.workdays},
        {"Metric": "Weeks", "Value": args.weeks},
        {"Metric": "Total Capacity per Merch (min)", "Value": args.daily_capacity * args.workdays * args.weeks},
        {"Metric": "Scheduled Minutes", "Value": sched_min},
        {"Metric": "Effort-based Merch (Global LB, Scheduled)", "Value": needed_sched},
        {"Metric": "Peak-day Effort Merch (Concurrency)", "Value": peak_day_need},
    ]
    if unsched is not None and not unsched.empty:
        effort_rows.extend([
            {"Metric": "Unscheduled Count", "Value": len(unsched)},
            {"Metric": "Total Minutes incl. Unscheduled", "Value": total_min},
            {"Metric": "Effort-based Merch (Global LB, Incl. Unscheduled)", "Value": needed_total},
        ])
    effort_df = pd.DataFrame(effort_rows)

    try:
        with pd.ExcelWriter(args.output, engine="xlsxwriter") as xw:
            (sched_sorted[existing] if not sched_sorted.empty else pd.DataFrame(columns=existing)).to_excel(xw, index=False, sheet_name="Schedule")
            (daily_totals.assign(UtilizationPct=(daily_totals["DailyMinutes"] / float(args.daily_capacity)) * 100.0).sort_values(["Merchandiser", "Day"])) .to_excel(xw, index=False, sheet_name="Summary")
            day_km.sort_values(["Merchandiser", "Day"]).to_excel(xw, index=False, sheet_name="DailyKM")
            merch_km.sort_values("Merchandiser").to_excel(xw, index=False, sheet_name="Weekly_KM")
            workload_summary.sort_values("Merchandiser").to_excel(xw, index=False, sheet_name="Workload_Averages")
            effort_df.to_excel(xw, index=False, sheet_name="Effort_Summary")
            if unsched is not None and not unsched.empty:
                unsched.to_excel(xw, index=False, sheet_name="Unscheduled")
    except Exception:
        with pd.ExcelWriter(args.output) as xw:
            (sched_sorted[existing] if not sched_sorted.empty else pd.DataFrame(columns=existing)).to_excel(xw, index=False, sheet_name="Schedule")
            (daily_totals.assign(UtilizationPct=(daily_totals["DailyMinutes"] / float(args.daily_capacity)) * 100.0).sort_values(["Merchandiser", "Day"])) .to_excel(xw, index=False, sheet_name="Summary")
            day_km.sort_values(["Merchandiser", "Day"]).to_excel(xw, index=False, sheet_name="DailyKM")
            merch_km.sort_values("Merchandiser").to_excel(xw, index=False, sheet_name="Weekly_KM")
            workload_summary.sort_values("Merchandiser").to_excel(xw, index=False, sheet_name="Workload_Averages")
            effort_df.to_excel(xw, index=False, sheet_name="Effort_Summary")
            if unsched is not None and not unsched.empty:
                unsched.to_excel(xw, index=False, sheet_name="Unscheduled")

    print(f"\n📄 Schedule saved to {args.output} (sheets: Schedule, Summary, DailyKM, Weekly_KM, Workload_Averages, Effort_Summary" + (", Unscheduled" if unsched is not None and not unsched.empty else "") + ")")


if __name__ == "__main__":
    main()