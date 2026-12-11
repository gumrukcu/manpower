#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Merchandiser scheduler — strict stickiness, zero over-capacity (auto-expand crews)
with detailed UNSCHEDULED reason reporting.

What's included (unchanged vs your latest):
- Road-network distances via OSRM (and haversine/geodesic fallback).
- Haversine-only mode supported too.
- Duplicate (Store, City) guard in planner & compressor (no two visits same day).
- Optional minimum spacing between same-store visits: --min_gap_days (in workdays).
- Radius or KMeans clustering.
- Fixed pool (--merch_count / --merch_names) or auto-expand crews.
- Optional day compression that keeps distance/capacity/duplicate/gap rules.
- Day/weekly KM and workload summaries, effort-based merch estimates.

NEW:
- Per-visit reason tracking whenever a visit cannot be placed:
  * capacity
  * duplicate_same_day
  * distance_all_day / distance_adjacent
  * min_gap_days
  * missing_gps (Lat/Long)
  * no_slot_found (fallback category)
- Writes detailed reasons to Unscheduled sheet and prints a console breakdown.
"""

from __future__ import annotations

from itertools import combinations

import argparse
import logging
import math
import sys
from collections import defaultdict, Counter
from functools import lru_cache
from hashlib import md5
from typing import List, Tuple, Optional, Dict, Any

# ---- Friendly dependency checks ----
try:
    import numpy as np
    import pandas as pd
except ImportError:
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
KM_PER_MILE = 1.609344
_SKIPPED_ROWS: Optional[pd.DataFrame] = None   # input rows that couldn't be planned (missing duration/frequency)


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
            "exclude": "ferry",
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


# ---- OSRM distance table, fetched once before planning ----
# Planning needs thousands of store-to-store distances. Asking OSRM for each pair separately
# (one HTTP request per pair) is very slow, so we fetch the whole store x store table up front
# with OSRM's /table service in blocks, and planning only looks distances up.
_ROAD_INDEX: Optional[Dict[Tuple[float, float], int]] = None   # (lat, lon) rounded -> row/col
_ROAD_MATRIX: Optional[np.ndarray] = None                       # km, NaN where OSRM had no route
_ROAD_MISSES = 0                                                # store pairs without a road distance


def build_osrm_matrix(points: List[Tuple[float, float]], base_url: str, *, block: int = 50,
                      pause: Optional[float] = None, retries: int = 3, timeout: float = 30.0) -> Dict[str, Any]:
    """Fetch road distances between all given points with OSRM /table, `block` x `block` per request
    (at most 2*block coordinates per request, within the public server's limit of 100).
    Stores the result for road_distance_km(). Returns stats for the log."""
    global _ROAD_INDEX, _ROAD_MATRIX, _ROAD_MISSES
    import time
    import requests

    uniq = list(dict.fromkeys((_round5(la), _round5(lo)) for la, lo in points))
    n = len(uniq)
    _ROAD_INDEX = {p: i for i, p in enumerate(uniq)}
    _ROAD_MATRIX = np.full((n, n), np.nan, dtype=np.float32)
    np.fill_diagonal(_ROAD_MATRIX, 0.0)
    _ROAD_MISSES = 0
    if pause is None:  # be polite to the free public demo server (about 1 request per second)
        pause = 1.0 if "router.project-osrm.org" in base_url else 0.0

    # Equal-sized blocks (e.g. 151 -> 38+38+38+37, not 50+50+50+1): a 1-location block would mean a
    # request from a store to itself, which OSRM rejects (and which we don't need: that distance is 0).
    if n <= 1:
        return {"points": n, "requests": 0, "failed_blocks": 0, "missing_pairs": 0, "seconds": 0.0}
    nblocks = -(-n // block)                      # ceil(n / block)
    size = -(-n // nblocks)                       # ceil(n / nblocks), always <= block
    blocks = [list(range(s, min(s + size, n))) for s in range(0, n, size)]
    requests_made = failed = succeeded = 0
    t0 = time.time()
    for src in blocks:
        for dst in blocks:
            idxs = list(dict.fromkeys(src + dst))          # unique coords used in this request
            pos = {g: k for k, g in enumerate(idxs)}
            coords = ";".join(f"{uniq[g][1]},{uniq[g][0]}" for g in idxs)  # OSRM wants lon,lat
            params = {"sources": ";".join(str(pos[g]) for g in src),
                      "destinations": ";".join(str(pos[g]) for g in dst),
                      "annotations": "distance"}
            url = f"{base_url.rstrip('/')}/table/v1/driving/{coords}"
            dist = None
            for attempt in range(retries):
                if requests_made and pause:
                    time.sleep(pause)
                requests_made += 1
                try:
                    r = requests.get(url, params=params, timeout=timeout)
                    if r.status_code == 429:                # rate limited: wait and retry
                        time.sleep(2 ** attempt)
                        continue
                    r.raise_for_status()
                    body = r.json()
                    if body.get("code") == "Ok" and body.get("distances") is not None:
                        dist = body["distances"]
                        break
                except Exception:
                    time.sleep(2 ** attempt)
            if dist is None:
                failed += 1
                if succeeded == 0:
                    # not a single block has worked: the server is unreachable, so stop waiting
                    return {"points": n, "requests": requests_made, "failed_blocks": len(blocks) ** 2,
                            "missing_pairs": int(np.isnan(_ROAD_MATRIX).sum()), "seconds": time.time() - t0}
                continue
            succeeded += 1
            for a, gi in enumerate(src):
                row = dist[a]
                for b, gj in enumerate(dst):
                    if row[b] is not None:
                        _ROAD_MATRIX[gi, gj] = float(row[b]) / 1000.0
    return {"points": n, "requests": requests_made, "failed_blocks": failed,
            "missing_pairs": int(np.isnan(_ROAD_MATRIX).sum()), "seconds": time.time() - t0}


def road_distance_km(lat1, lon1, lat2, lon2, engine: Optional[str], base_url: Optional[str]) -> Optional[float]:
    global _ROAD_MISSES
    if engine == "osrm" and base_url:
        if _ROAD_MATRIX is not None:
            i = _ROAD_INDEX.get((_round5(lat1), _round5(lon1)))
            j = _ROAD_INDEX.get((_round5(lat2), _round5(lon2)))
            if i is None or j is None:
                # not a store pair (e.g. the centroid used to pick a route's first stop):
                # straight-line distance is fine there, and avoids a slow single request
                return None
            km = float(_ROAD_MATRIX[i, j])
            if math.isnan(km):
                _ROAD_MISSES += 1   # OSRM had no route for this pair -> straight-line fallback
                return None
            return km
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



# ----------------------------
# Intra-day route optimization (zig-zag fix; uses existing dist_km)
# ----------------------------
def _order_nearest_neighbor(visits, *, distance_model: str, road_engine: str, router_url: Optional[str],
                            start: Optional[Tuple[float, float]] = None):
    pts = [v for v in visits if pd.notna(v.get("Lat")) and pd.notna(v.get("Long"))]
    missing = [v for v in visits if v not in pts]
    if len(pts) <= 2 and start is None:
        return visits[:]
    if not pts:
        return visits[:]
    # seed: the stop nearest to the home base if there is one, else nearest to the centroid
    if start is not None:
        cy, cx = float(start[0]), float(start[1])
    else:
        cy = sum(float(p["Lat"]) for p in pts) / len(pts)
        cx = sum(float(p["Long"]) for p in pts) / len(pts)
    def d_cent(i):
        q = pts[i]
        return dist_km(cy, cx, float(q["Lat"]), float(q["Long"]), distance_model, road_engine=road_engine, router_url=router_url)
    start_idx = min(range(len(pts)), key=d_cent)
    unvisited = set(range(len(pts)))
    order = []
    cur = start_idx
    while unvisited:
        order.append(cur); unvisited.remove(cur)
        if not unvisited:
            break
        clat, clon = float(pts[cur]["Lat"]), float(pts[cur]["Long"])
        def d(j):
            q = pts[j]
            return dist_km(clat, clon, float(q["Lat"]), float(q["Long"]), distance_model, road_engine=road_engine, router_url=router_url)
        cur = min(unvisited, key=d)
    return [pts[i] for i in order] + missing

def _two_opt_once(visits, *, distance_model: str, road_engine: str, router_url: Optional[str]):
    best = visits[:]
    n = len(best)
    if n < 4:
        return best
    improved = False
    for i in range(1, n-2):
        for k in range(i+1, n-1):
            A, B = best[i-1], best[i]
            C, D = best[k], best[k+1]
            if any(pd.isna(x.get("Lat")) or pd.isna(x.get("Long")) for x in (A,B,C,D)):
                continue
            cur = (dist_km(float(A["Lat"]), float(A["Long"]), float(B["Lat"]), float(B["Long"]), distance_model, road_engine=road_engine, router_url=router_url) +
                   dist_km(float(C["Lat"]), float(C["Long"]), float(D["Lat"]), float(D["Long"]), distance_model, road_engine=road_engine, router_url=router_url))
            alt = (dist_km(float(A["Lat"]), float(A["Long"]), float(C["Lat"]), float(C["Long"]), distance_model, road_engine=road_engine, router_url=router_url) +
                   dist_km(float(B["Lat"]), float(B["Long"]), float(D["Lat"]), float(D["Long"]), distance_model, road_engine=road_engine, router_url=router_url))
            if alt + 1e-9 < cur:
                best[i:k+1] = list(reversed(best[i:k+1]))
                improved = True
    return best

def reorder_day_visits(visits, *, distance_model: str, road_engine: str, router_url: Optional[str],
                       base: Optional[Tuple[float, float]] = None):
    """Greedy NN + one-pass 2-opt; preserves non-GPS items at end in original order.
    With a home base, the route starts and ends at the base (the base stays fixed at both ends)."""
    if base is None:
        if len(visits) < 3:
            return visits[:]
        return _two_opt_once(_order_nearest_neighbor(visits, distance_model=distance_model, road_engine=road_engine, router_url=router_url),
                             distance_model=distance_model, road_engine=road_engine, router_url=router_url)
    pts = [v for v in visits if pd.notna(v.get("Lat")) and pd.notna(v.get("Long"))]
    missing = [v for v in visits if v not in pts]
    if not pts:
        return visits[:]
    ordered = _order_nearest_neighbor(pts, distance_model=distance_model, road_engine=road_engine,
                                      router_url=router_url, start=base)
    home = {"Lat": float(base[0]), "Long": float(base[1]), "_home": True}
    loop = _two_opt_once([home] + ordered + [dict(home)], distance_model=distance_model,
                         road_engine=road_engine, router_url=router_url)
    return [v for v in loop if not v.get("_home")] + missing


def even_weekday_patterns(n: int, workdays: int) -> List[frozenset]:
    """Weekday sets (0 = first workday) for n visits a week that are spread as evenly as possible over
    the whole plan: with the same weekdays every week, the gaps between consecutive visits — counting
    across the weekend into the next week — are all floor(workdays/n) or ceil(workdays/n) workdays.
    E.g. 2 visits on 5 workdays -> gaps of 2-3 (Mon/Wed, Mon/Thu, Tue/Thu, Tue/Fri, Wed/Fri; never Mon/Fri)."""
    if n <= 0 or n > workdays:
        return []
    lo, hi = workdays // n, -(-workdays // n)
    out = []
    for combo in combinations(range(workdays), n):
        gaps = [combo[i + 1] - combo[i] for i in range(n - 1)] + [combo[0] + workdays - combo[-1]]
        if all(lo <= g <= hi for g in gaps):
            out.append(frozenset(combo))
    return out


def _route_km(visits, base, distance_model: str, road_engine: str, router_url: Optional[str]) -> float:
    """Length of a day's route in the given order (from and back to the base when there is one)."""
    pts = [(float(v["Lat"]), float(v["Long"])) for v in visits if pd.notna(v.get("Lat")) and pd.notna(v.get("Long"))]
    if base is not None and pts:
        pts = [tuple(base)] + pts + [tuple(base)]
    return sum(dist_km(a[0], a[1], b[0], b[1], distance_model, road_engine=road_engine, router_url=router_url)
               for a, b in zip(pts, pts[1:]))


# =========================
# Areas + home bases
# =========================

def assign_areas(df: pd.DataFrame, area_km: float) -> Tuple[pd.DataFrame, Dict[str, Dict[str, Any]]]:
    """Group cities into areas: cities whose centres (mean of their stores) are within `area_km`
    of each other end up in the same area (chained, e.g. Gaziantep + Kilis).
    Each area's home base is its most central store (smallest total distance to the area's stores),
    so the base is always a real, reachable location.
    Returns df with an 'Area' column and {area: {"lat", "lon", "store", "cities"}}."""
    df = df.copy()
    city = df["City"].astype(str).str.strip()
    norm = city.str.upper()
    gps = df[["Lat", "Long"]].notna().all(axis=1)
    cent = df[gps].assign(_c=norm[gps]).groupby("_c")[["Lat", "Long"]].mean()
    rows = df[gps].assign(_c=norm[gps]).groupby("_c").size()

    names = list(cent.index)
    parent = {c: c for c in names}
    def find(c):
        while parent[c] != c:
            parent[c] = parent[parent[c]]
            c = parent[c]
        return c
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if _haversine_km(cent.at[a, "Lat"], cent.at[a, "Long"], cent.at[b, "Lat"], cent.at[b, "Long"]) <= float(area_km):
                parent[find(a)] = find(b)

    groups: Dict[str, List[str]] = defaultdict(list)
    for c in names:
        groups[find(c)].append(c)
    display = dict(zip(norm, city))                     # normalised -> as written in the input
    city_to_area: Dict[str, str] = {}
    areas: Dict[str, Dict[str, Any]] = {}
    for members in groups.values():
        members = sorted(members, key=lambda c: (-int(rows.get(c, 0)), c))
        area = display.get(members[0], members[0])      # named after its biggest city
        for c in members:
            city_to_area[c] = area
        areas[area] = {"cities": [display.get(c, c) for c in members]}

    df["Area"] = norm.map(city_to_area)
    if df["Area"].isna().any():                          # cities without any GPS: join the biggest area
        biggest = max(areas, key=lambda a: int((df["Area"] == a).sum())) if areas else "Area"
        df["Area"] = df["Area"].fillna(biggest)

    for area in areas:
        pts = df[(df["Area"] == area) & gps][["Lat", "Long", "Store Name"]].drop_duplicates(subset=["Lat", "Long"])
        lat = np.radians(pts["Lat"].to_numpy(float)); lon = np.radians(pts["Long"].to_numpy(float))
        dphi = lat[:, None] - lat[None, :]; dlam = lon[:, None] - lon[None, :]
        h = np.sin(dphi / 2) ** 2 + np.cos(lat)[:, None] * np.cos(lat)[None, :] * np.sin(dlam / 2) ** 2
        total = (2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))).sum(axis=1)
        k = int(np.argmin(total))
        areas[area].update({"lat": float(pts["Lat"].iat[k]), "lon": float(pts["Long"].iat[k]),
                            "store": str(pts["Store Name"].iat[k])})
    return df, areas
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

    # normalize numeric columns
    for col in ["Lat", "Long", "Estimated Duration In a store", "Estimated Travel Time", "Frequency", "Cluster"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Lat/Long are optional: without them stores are grouped by city and travel counts as 0
    for col in ("Lat", "Long"):
        if col not in df.columns:
            df[col] = np.nan

    # required inputs
    required = ["City", "Store Name", "Estimated Duration In a store", "Frequency"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # rows without duration/frequency can't be planned: keep them aside so they are reported, not lost
    bad = df["Estimated Duration In a store"].isna() | df["Frequency"].isna()
    skipped = df[bad].copy()
    if not skipped.empty:
        skipped.insert(0, "Excel row", skipped.index + 2)   # +2: header row and 1-based numbering
        skipped["Missing"] = [", ".join(c for c, miss in (("Estimated Duration In a store", pd.isna(d)), ("Frequency", pd.isna(f))) if miss)
                              for d, f in zip(skipped["Estimated Duration In a store"], skipped["Frequency"])]
    df = df[~bad].copy()
    global _SKIPPED_ROWS
    _SKIPPED_ROWS = skipped

    # if Cluster provided, keep it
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
        ncl = int(labels.max()) + 1 if len(labels) else 0
        logging.info(f"📦 Radius clustering (DBSCAN) eps={cluster_radius_km} km → clusters={ncl}")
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
# Scheduler (store-level planning) — with REASON TRACKING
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
    min_gap_days: int = 0,
    area_bases: Optional[Dict[str, Dict[str, Any]]] = None,
    keep_store_together: bool = True,
    partial_stores: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, Counter]:
    """area_bases: when given (home-base mode), df has an 'Area' column; every merchandiser belongs
    to one area, starts and ends each day at that area's base, and only serves stores in that area."""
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
    rounded_away = int(((base_freq > 0) & (df["Total Visits"] == 0)).sum())
    if rounded_away:
        print(f"ℹ️ {rounded_away} store(s) get 0 visits in this period: their monthly frequency rounds to 0 "
              f"over {weeks} week(s).")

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
            Counter(),
        )

    day_to_index = {d: i for i, d in enumerate(days)}

    # ===== Even-distribution helpers =====
    def even_weeks(n_visits: int, n_weeks: int, phase: float = 0.0) -> List[int]:
        """Weeks (1-based) for a monthly store's visits, evenly spaced over the plan, counting across the
        end of the plan into the next period (e.g. 2 visits in 4 weeks -> weeks 1+3 or 2+4, always
        2 weeks apart). phase (0..1, from the store name) shifts the start so stores are spread over
        all weeks instead of piling onto the same ones."""
        if n_visits <= 0 or n_weeks <= 0:
            return []
        step = n_weeks / float(n_visits)
        return [min(n_weeks, int(math.floor(phase * step + i * step + 1e-9)) + 1) for i in range(n_visits)]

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

    unscheduled: List[Dict[str, Any]] = []
    reason_totals = Counter()
    merch_area: Dict[str, str] = {}      # home-base mode: merchandiser -> area
    area_count: Dict[str, int] = {}      # home-base mode: merchandisers opened per area
    merch_base: Dict[str, Tuple[float, float]] = {}   # home-base mode: merchandiser -> base (lat, lon)
    store_days: Dict[Tuple[str, str], List[int]] = {}  # day indexes each store already has (all merchandisers)
    local_bases: List[Dict[str, Any]] = []            # merchandisers based at a far-away store

    # planner helpers — tries to place all visits for a store on one merch (strict stickiness)
    def _try_place_store_on_merch(
        merch: str, visits: List[Dict[str, Any]], *, cal: Dict[str, Any],
        base_rot_seed: int, max_km_same_day: float, distance_model: str,
        avg_speed_kmph: float, default_travel: Optional[float], daily_capacity: float,
        distance_scope: str, fast: bool, road_engine: str, router_url: Optional[str],
        min_gap_days: int, day_to_index: Dict[str, int],
        reason_counter_accum: Counter, base: Optional[Tuple[float, float]] = None,
        prior_idx: Optional[List[int]] = None, allow_partial: bool = False,
    ) -> Optional[List[Tuple[Optional[str], Any]]]:
        """Simulate placing `visits` (all of one store, or one visit when stores may be split) on `merch`.
        Returns one entry per visit: (day, travel_minutes), or (None, reason) for a visit that doesn't fit
        (only with allow_partial). Returns None if nothing can be placed (or, without allow_partial,
        if any visit doesn't fit)."""
        store_idx: List[int] = list(prior_idx or [])   # days this store already has (any merchandiser)
        # shadow state we mutate while simulating placements
        shadow = {d: {"total": float(cal[d]["total"]),
                      "last_lat": cal[d]["last_lat"],
                      "last_lon": cal[d]["last_lon"],
                      "stores": set(cal[d]["stores"])} for d in cal}

        # last placed day-index per (Store,City) for gap logic (seed from current calendar)
        last_idx_by_store: Dict[Tuple[str, str], int] = {}
        for dlab in cal:
            for x in cal[dlab]["visits"]:
                key = (x["Store"], x["City"])
                last_idx_by_store[key] = max(last_idx_by_store.get(key, -10**9), day_to_index[dlab])

        def _can(day_label: str, v: Dict[str, Any]) -> Tuple[bool, float, Optional[str]]:
            # duplicate guard (use shadow!)
            if (v["Store"], v["City"]) in shadow[day_label]["stores"]:
                return (False, 0.0, "duplicate_same_day")

            # visit spacing: never twice on one day, and visits spread evenly over the plan
            idx = day_to_index[day_label]
            if any(o == idx for o in store_idx):
                return (False, 0.0, "duplicate_same_day")
            patterns = v.get("Patterns")
            week_pats = v.get("WeekPatterns")
            if week_pats:
                # monthly: one visit per week, same weekday each time, weeks evenly spaced over the plan
                weeks_used = [o // workdays for o in store_idx] + [idx // workdays]
                wds_used = {o % workdays for o in store_idx} | {idx % workdays}
                if (len(wds_used) > 1 or len(set(weeks_used)) < len(weeks_used)
                        or not any(set(weeks_used) <= p for p in week_pats)):
                    return (False, 0.0, "visit_spacing")
            elif patterns:
                # same weekdays every week, chosen from the evenly spaced patterns (see even_weekday_patterns)
                used = {o % workdays for o in store_idx} | {idx % workdays}
                if not any(used <= p for p in patterns):
                    return (False, 0.0, "visit_spacing")
            else:
                # uneven weekly counts / monthly: same-week visits at least MinGap workdays apart
                gap = int(v.get("MinGap", 1) or 1)
                for o in store_idx:
                    if o // workdays == idx // workdays and abs(o - idx) < gap:
                        return (False, 0.0, "visit_spacing")

            # min gap guard (workday slots)
            if min_gap_days and min_gap_days > 0:
                key = (v["Store"], v["City"])
                prev_idx = last_idx_by_store.get(key, None)
                if prev_idx is not None:
                    cur_idx = day_to_index[day_label]
                    if (cur_idx - prev_idx) < int(min_gap_days):
                        return (False, 0.0, "min_gap_days")

            # distance guard (only if there's at least one visit on that day)
            slot = shadow[day_label]
            if max_km_same_day and cal[day_label]["visits"]:
                v_lat_ok = pd.notna(v.get("Lat")) and pd.notna(v.get("Long"))
                if not v_lat_ok:
                    # if distance constraint exists and we can't evaluate, consider as missing_gps
                    return (False, 0.0, "missing_gps")
                if distance_scope == "adjacent":
                    if slot["last_lat"] is not None and slot["last_lon"] is not None:
                        km = dist_km(slot["last_lat"], slot["last_lon"], v["Lat"], v["Long"],
                                     model=distance_model, road_engine=road_engine, router_url=router_url)
                        if km > max_km_same_day:
                            return (False, 0.0, "distance_adjacent")
                else:
                    # all_day: check vs all existing stops that day (from *cal*, not shadow)
                    for x in cal[day_label]["visits"]:
                        if all(pd.notna([x.get("Lat"), x.get("Long"), v.get("Lat"), v.get("Long")])):
                            km = dist_km(x["Lat"], x["Long"], v["Lat"], v["Long"],
                                         model=distance_model, road_engine=road_engine, router_url=router_url)
                            if km > max_km_same_day:
                                return (False, 0.0, "distance_all_day")

            # compute incremental travel minutes
            has_gps = pd.notna(v["Lat"]) and pd.notna(v["Long"])
            ret = 0.0   # home-base mode: minutes to drive back to the base after this (new last) stop
            if default_travel is not None:
                tmin = float(default_travel)
                if base is not None:
                    ret = float(default_travel)
            else:
                if slot["last_lat"] is not None and slot["last_lon"] is not None and has_gps:
                    km = dist_km(slot["last_lat"], slot["last_lon"], v["Lat"], v["Long"],
                                 model=distance_model, road_engine=road_engine, router_url=router_url)
                    tmin = (km / avg_speed_kmph) * 60.0
                elif base is not None and has_gps:   # first stop of the day: drive from the base
                    km = dist_km(base[0], base[1], v["Lat"], v["Long"],
                                 model=distance_model, road_engine=road_engine, router_url=router_url)
                    tmin = (km / avg_speed_kmph) * 60.0
                else:
                    tmin = 0.0
                if base is not None and has_gps:
                    km_back = dist_km(v["Lat"], v["Long"], base[0], base[1],
                                      model=distance_model, road_engine=road_engine, router_url=router_url)
                    ret = (km_back / avg_speed_kmph) * 60.0

            # capacity guard (incl. the drive home in home-base mode)
            if slot["total"] + v["Duration"] + tmin + ret > daily_capacity:
                return (False, tmin, "capacity")

            return (True, tmin, None)

        # A store with fixed, evenly spaced days (all its visits together): try every allowed combination
        # as a whole, the busiest days first, so one full day doesn't block a combination that would fit.
        #  - weekly (Patterns): the same weekday pattern in every week it is visited
        #  - monthly (WeekPatterns): evenly spaced weeks, always on the same weekday
        cands: List[List[str]] = []
        if len(visits) > 1 and not store_idx:
            if all(v.get("WeekPatterns") for v in visits):
                cands = [[days[w * workdays + wd] for w in sorted(p)]
                         for p in visits[0]["WeekPatterns"] for wd in range(workdays)]
            elif all(v.get("Patterns") for v in visits):
                wk_of = [v["PreferredDaysOrdered"][0].split("-")[0] for v in visits]
                for p in visits[0]["Patterns"]:
                    wds, labs, k = sorted(p), [], Counter()
                    for w in wk_of:
                        labs.append(f"{w}-{day_names[wds[k[w]]]}" if k[w] < len(wds) else "")
                        k[w] += 1
                    cands.append(labs)
            cands = [c for c in cands if len(c) == len(visits) and all(d in shadow for d in c)]
        if cands:
            order = {d: i for i, d in enumerate(visits[0]["PreferredDaysOrdered"])}
            cands.sort(key=lambda labs: (-sum(shadow[d]["total"] for d in labs), order.get(labs[0], len(order))))
            for labs in cands:
                saved = {d: (shadow[d]["total"], shadow[d]["last_lat"], shadow[d]["last_lon"],
                             set(shadow[d]["stores"])) for d in labs}
                trial: List[Tuple[Optional[str], Any]] = []
                for v, dlab in zip(visits, labs):
                    ok, tmin, _why = _can(dlab, v)
                    if not ok:
                        break
                    slot = shadow[dlab]
                    slot["total"] += v["Duration"] + tmin
                    if pd.notna(v["Lat"]) and pd.notna(v["Long"]):
                        slot["last_lat"], slot["last_lon"] = float(v["Lat"]), float(v["Long"])
                    slot["stores"].add((v["Store"], v["City"]))
                    store_idx.append(day_to_index[dlab])
                    trial.append((dlab, tmin))
                if len(trial) == len(visits):
                    return trial
                for d, (tot, la, lo, sts) in saved.items():   # undo this combination
                    shadow[d].update(total=tot, last_lat=la, last_lon=lo, stores=sts)
                del store_idx[len(store_idx) - len(trial):]
            # nothing fits completely: fall through (partial mode places what fits; reasons are counted)

        placements: List[Tuple[Optional[str], Any]] = []
        placed_any = False

        for v in visits:
            # a visit may only go on its allowed days (PreferredDaysOrdered: its own week; monthly stores: any week of an evenly spaced pattern)
            lst = v.get("PreferredDaysOrdered") or []
            placed = False
            local_fail_reasons = Counter()
            # densify: fill already-used days of that week before opening a new one
            for dlab in sorted(lst, key=lambda d: shadow[d]["total"], reverse=True):
                ok, tmin, why = _can(dlab, v)
                if ok:
                    slot = shadow[dlab]
                    slot["total"] += v["Duration"] + tmin
                    if pd.notna(v["Lat"]) and pd.notna(v["Long"]):
                        slot["last_lat"], slot["last_lon"] = float(v["Lat"]), float(v["Long"])
                    slot["stores"].add((v["Store"], v["City"]))  # mark store on that day
                    placements.append((dlab, tmin))
                    last_idx_by_store[(v["Store"], v["City"])] = day_to_index[dlab]
                    store_idx.append(day_to_index[dlab])
                    placed = placed_any = True
                    break
                local_fail_reasons[why or "no_slot_found"] += 1

            if not placed:
                top_reason, _ = (local_fail_reasons.most_common(1)[0]
                                 if local_fail_reasons else ("no_slot_found", 1))
                reason_counter_accum[top_reason] += 1
                if not allow_partial:
                    return None  # all-or-nothing: the whole store fails on this merch
                placements.append((None, top_reason))

        return placements if placed_any else None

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
                target_weeks = even_weeks(total_v, weeks, phase=(_stable_id(store_key + '|weeks') % 997) / 997.0)
                per_week_n = Counter(target_weeks)
                base_rot = _stable_id(store_key) % workdays
                # At most one visit a week: the planner picks the weeks itself, from the evenly spaced
                # week patterns (WeekPatterns), always on the same weekday. The days are ordered from the
                # store's own starting week and weekday, which only breaks ties between equally busy days.
                flex = keep_store_together and 1 < weeks and total_v <= weeks   # split mode: fixed weeks (below)
                week_pats = [frozenset(p) for p in even_weekday_patterns(total_v, weeks)] if flex else None
                if flex:
                    w0 = target_weeks[0] - 1
                    wk_order = list(range(w0, weeks)) + list(range(0, w0))
                    all_days = [f"Week{w + 1}-{d}" for w in wk_order
                                for d in (day_names[base_rot:] + day_names[:base_rot])]
                for i, wk in enumerate(target_weeks):
                    day_order = day_names[base_rot:] + day_names[:base_rot]
                    start = (i * (workdays // max(1, len(target_weeks)))) % workdays
                    week_days = [f"Week{wk}-{d}" for d in (day_order[start:] + day_order[:start])]
                    tasks_by_store[(store_name, city_name)].append({
                        "WeekPatterns": week_pats, "FixedWeekDays": week_days,
                        "Store": store_name, "City": city_name, "Cluster": int(cluster_id),
                        "Duration": float(row["Estimated Duration In a store"]),
                        "Lat": row.get("Lat", np.nan), "Long": row.get("Long", np.nan),
                        "PreferredDaysOrdered": all_days if flex else week_days, "Monthly": True, "TotalV": total_v,
                        "Area": row.get("Area") if area_bases else None,
                        "MinGap": max(1, workdays // per_week_n[wk]),
                        "TooMany": per_week_n[wk] > workdays,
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
                            "Area": row.get("Area") if area_bases else None,
                            "MinGap": max(1, workdays // n_in_week),
                            "TooMany": n_in_week > workdays,
                        })

        # Spacing per store and week (not per input row: duplicate rows of one store add up):
        # visits that week n -> at least workdays // n days apart; n > workdays can't all fit.
        # If the store has the same number of visits in every week it is visited, it keeps the same
        # weekdays every week, spaced evenly across weekends (Patterns); otherwise MinGap applies.
        for _tasks in tasks_by_store.values():
            if any(t.get("WeekPatterns") for t in _tasks):
                if all(t.get("WeekPatterns") for t in _tasks) and len(_tasks) <= weeks:
                    for t in _tasks:   # flexible monthly store: checked by WeekPatterns in _can
                        t["MinGap"], t["TooMany"], t["Patterns"] = 1, False, None
                    continue
                for t in _tasks:       # same store also listed with other visits: use the fixed weeks
                    t["WeekPatterns"] = None
                    t["PreferredDaysOrdered"] = t["FixedWeekDays"]
            _per_week = Counter(t["PreferredDaysOrdered"][0].split("-")[0] for t in _tasks)
            _counts = set(_per_week.values())
            _patterns = (even_weekday_patterns(next(iter(_counts)), workdays)
                         if len(_counts) == 1 and next(iter(_counts)) <= workdays else None)
            for t in _tasks:
                n_w = _per_week[t["PreferredDaysOrdered"][0].split("-")[0]]
                t["MinGap"] = max(1, workdays // n_w)
                t["TooMany"] = n_w > workdays
                t["Patterns"] = _patterns or None

        for (store, city), store_visits in tasks_by_store.items():
            base_rot = _stable_id(f"{store}|{city}") % L
            store_area = store_visits[0].get("Area") if area_bases else None
            store_base = ((area_bases[store_area]["lat"], area_bases[store_area]["lon"])
                          if area_bases and store_area in area_bases else None)

            # merch pool: create at least one if auto mode and empty (home-base mode creates per area on demand)
            if not merch_schedules and not area_bases:
                merch_schedules["Merch_1"] = {d: {"total": 0.0, "visits": [], "stores": set(), "last_lat": None, "last_lon": None} for d in days}

            # keep_store_together: all visits of the store go to one merchandiser (one unit);
            # otherwise each visit is placed on its own and may go to a different merchandiser
            units = [store_visits] if keep_store_together else [[v] for v in store_visits]
            skey = (store, city)

            for visits in units:
                prior = store_days.get(skey, [])
                try_reasons = Counter()

                def _attempt(merch, cal, base):
                    return _try_place_store_on_merch(
                        merch, visits, cal=cal, base_rot_seed=base_rot,
                        max_km_same_day=max_km_same_day, distance_model=distance_model,
                        avg_speed_kmph=avg_speed_kmph, default_travel=default_travel,
                        daily_capacity=daily_capacity, distance_scope=distance_scope, fast=fast,
                        road_engine=road_engine, router_url=router_url, min_gap_days=min_gap_days,
                        day_to_index=day_to_index, reason_counter_accum=try_reasons, base=base,
                        prior_idx=prior, allow_partial=partial_stores,
                    )

                def _score(plan, cal):
                    # most visits placed first, then fewest added minutes, then lightest busiest day
                    impacted, add_min, n_ok = {}, 0.0, 0
                    for (dlab, tmin), v in zip(plan, visits):
                        if dlab is None:
                            continue
                        n_ok += 1
                        add = v["Duration"] + tmin
                        add_min += add
                        impacted[dlab] = impacted.get(dlab, 0.0) + add
                    max_final = max((cal[dl]["total"] + delta) for dl, delta in impacted.items()) if impacted else 0.0
                    return (-n_ok, add_min, max_final)

                # try existing merchs first
                best_choice = None
                for merch, cal in merch_schedules.items():
                    if area_bases and merch_area.get(merch) != store_area:
                        continue   # merchandisers only serve stores in their own area
                    plan = _attempt(merch, cal, merch_base.get(merch))
                    if plan is not None:
                        score = _score(plan, cal)
                        if (best_choice is None) or (score < best_choice[2]):
                            best_choice = (merch, plan, score)

                # if nobody can take all of it, open a new merch (auto-expansion) unless fixed pool
                if (best_choice is None or -best_choice[2][0] < len(visits)) and not fixed_mode:
                    if area_bases:
                        area_count[store_area] = area_count.get(store_area, 0) + 1
                        new_merch = f"{store_area}-{area_count[store_area]}"
                        merch_area[new_merch] = store_area
                    else:
                        new_merch = f"Merch_{len(merch_schedules) + 1}"
                    merch_schedules[new_merch] = {d: {"total": 0.0, "visits": [], "stores": set(), "last_lat": None, "last_lon": None} for d in days}
                    cal = merch_schedules[new_merch]
                    plan = _attempt(new_merch, cal, store_base)
                    new_base = store_base
                    v0 = visits[0]
                    if (area_bases and (plan is None or any(d is None for d, _ in plan))
                            and pd.notna(v0.get("Lat")) and pd.notna(v0.get("Long"))):
                        # Too far from the area base to fit in a day: this merchandiser lives near the store
                        local = (float(v0["Lat"]), float(v0["Long"]))
                        plan_local = _attempt(new_merch, cal, local)
                        if plan_local is not None and (plan is None or _score(plan_local, cal) < _score(plan, cal)):
                            plan, new_base = plan_local, local
                    new_score = _score(plan, cal) if plan is not None else None
                    if new_score is not None and (best_choice is None or new_score[0] < best_choice[2][0]):
                        best_choice = (new_merch, plan, new_score)
                        if area_bases:
                            merch_base[new_merch] = new_base
                            if new_base != store_base:
                                km_away = (_haversine_km(new_base[0], new_base[1], store_base[0], store_base[1])
                                           if store_base else float("nan"))
                                local_bases.append({"merch": new_merch, "store": v0["Store"], "km": km_away})
                    else:   # the new merchandiser doesn't help: don't keep an empty one
                        del merch_schedules[new_merch]
                        if area_bases:
                            del merch_area[new_merch]
                            area_count[store_area] -= 1

                # nothing placed at all: mark all visits of this unit unscheduled with a reason
                if best_choice is None:
                    too_long = [v for v in visits if float(v["Duration"]) > float(daily_capacity)]
                    top_reason = (try_reasons.most_common(1)[0][0] if try_reasons else "no_slot_found")
                    if not too_long and any(v.get("TooMany") for v in visits):
                        top_reason = "more_visits_per_week_than_workdays"
                    for v in visits:
                        reason = "visit duration > daily_capacity" if too_long else top_reason
                        reason_totals["visit_gt_daily_capacity" if too_long else top_reason] += 1
                        unscheduled.append({
                            "Store": v["Store"], "City": v["City"], "Cluster": v["Cluster"],
                            "Reason": reason, "Duration": float(v["Duration"]),
                            "Lat": v.get("Lat", np.nan), "Long": v.get("Long", np.nan),
                        })
                    continue

                merch, plan, _ = best_choice
                cal = merch_schedules[merch]
                for v, (day_label, tmin) in zip(visits, plan):
                    if day_label is None:   # partial mode: this visit didn't fit
                        reason = ("visit duration > daily_capacity" if float(v["Duration"]) > float(daily_capacity)
                                  else "more_visits_per_week_than_workdays" if v.get("TooMany") else tmin)
                        reason_totals["visit_gt_daily_capacity" if reason == "visit duration > daily_capacity" else reason] += 1
                        unscheduled.append({
                            "Store": v["Store"], "City": v["City"], "Cluster": v["Cluster"],
                            "Reason": reason, "Duration": float(v["Duration"]),
                            "Lat": v.get("Lat", np.nan), "Long": v.get("Long", np.nan),
                        })
                        continue
                    rec = {**v, "ActualTravel": float(tmin), "OverCapacity": 0}
                    slot = cal[day_label]
                    slot["visits"].append(rec)
                    slot["total"] += v["Duration"] + float(tmin)
                    slot["stores"].add((v["Store"], v["City"]))
                    if pd.notna(v["Lat"]) and pd.notna(v["Long"]):
                        slot["last_lat"], slot["last_lon"] = float(v["Lat"]), float(v["Long"])
                    store_days.setdefault(skey, []).append(day_to_index[day_label])

    # ---- flatten to dataframe ----
    all_rows: List[Dict[str, Any]] = []
    for merch, plans in merch_schedules.items():
        m_area = merch_area.get(merch)
        m_base = merch_base.get(merch) if area_bases else None
        for day, info in plans.items():
            # reorder within-day to minimize zig-zag (from and back to the base in home-base mode)
            _ordered = reorder_day_visits(info["visits"], distance_model=distance_model, road_engine=road_engine,
                                          router_url=router_url, base=m_base)
            # The capacity check used the order in which visits were added. Re-ordering usually shortens the
            # route but isn't guaranteed to, so keep whichever is shorter: the day then never exceeds capacity.
            if _route_km(info["visits"], m_base, distance_model, road_engine, router_url) + 1e-9 < \
                    _route_km(_ordered, m_base, distance_model, road_engine, router_url):
                _ordered = list(info["visits"])
            for seq, visit in enumerate(_ordered, start=1):
                rec = visit.copy()
                rec.update({"Merchandiser": merch, "Day": day, "Seq": seq})
                if m_base is not None:
                    rec.update({"Area": m_area, "BaseLat": m_base[0], "BaseLong": m_base[1]})
                else:
                    rec.pop("Area", None)
                all_rows.append(rec)

    out = pd.DataFrame(all_rows)
    for lb in local_bases:
        print(f"🏠 {lb['merch']} is based at {lb['store']} ({lb['km']:.0f} km straight-line from the area base): "
              f"too far for a daily trip from there.")
    return out, pd.DataFrame(unscheduled), reason_totals


# =========================
# Merge underutilized (unchanged)
# =========================

def merge_underutilized(
    schedule_df: pd.DataFrame,
    *,
    daily_capacity: float,
    max_km_same_day: float,
    distance_model: str,
    threshold: float,
    cross_cluster: bool = False,
    road_engine: str = "none",
    router_url: Optional[str] = None,
    allow_new_days: bool = True,
    avg_speed_kmph: float = 30.0,
    default_travel: Optional[float] = None,
    distance_scope: str = "all_day",
) -> pd.DataFrame:
    if threshold <= 0:
        return schedule_df

    df = schedule_df.copy().reset_index(drop=True)

    df["_VisitMin"] = (
        pd.to_numeric(df.get("Duration", 0.0), errors="coerce").fillna(0.0) +
        pd.to_numeric(df.get("ActualTravel", 0.0), errors="coerce").fillna(0.0)
    )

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
        sel = (df["Merchandiser"] == target_merch) & (df["Day"].astype(str) == str(target_day))
        # no duplicate (Store, City)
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
                    for lat, lon in coords.itertuples(index=False, name=None):
                        km = dist_km(lat, lon, row["Lat"], row["Long"],
                                     model=distance_model, road_engine=road_engine, router_url=router_url)
                        if km > max_km_same_day:
                            return False

        # capacity guard — estimate extra travel minutes if using adjacent scope
        if default_travel is not None:
            extra_travel_min = float(default_travel)
        else:
            extra_travel_min = 0.0
            if distance_scope == "adjacent":
                prev_lat, prev_lon = last_latlon_for_day(target_merch, target_day)
                if prev_lat is not None and prev_lon is not None and pd.notna(row.get("Lat")) and pd.notna(row.get("Long")):
                    km = dist_km(prev_lat, prev_lon, row["Lat"], row["Long"], model=distance_model, road_engine=road_engine, router_url=router_url)
                    extra_travel_min = (km / float(avg_speed_kmph)) * 60.0

        row_minutes = float(pd.to_numeric(row.get("Duration", 0.0), errors="coerce")) + float(extra_travel_min)
        if day_load(target_merch, target_day) + row_minutes > float(daily_capacity):
            return False

        return True

    changed_any = False

    def cluster_masks(_df, cross):
        if cross:
            return [("ALL", np.ones(len(_df), dtype=bool))]
        ids = sorted(_df["Cluster"].dropna().unique().tolist())
        return [(cid, _df["Cluster"] == cid) for cid in ids]

    for _, c_mask in cluster_masks(df, cross_cluster):
        improved = True
        while improved:
            improved = False

            daily = (
                df.loc[c_mask]
                .groupby(["Merchandiser", "Day"], as_index=False)["_VisitMin"]
                .sum().rename(columns={"_VisitMin": "DailyMin"})
            )
            if daily.empty:
                continue

            util = (daily.groupby("Merchandiser")["DailyMin"].mean() / float(daily_capacity)).sort_values()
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
                        cand_days = list(all_days) if allow_new_days else df.loc[(df["Merchandiser"] == tgt) & c_mask, "Day"].astype(str).drop_duplicates().tolist()
                        cand_days.sort(key=lambda d: day_load(tgt, d))  # densify

                        for tgt_day in cand_days:
                            if ok_same_day(tgt, tgt_day, row):
                                df.at[idx, "Merchandiser"] = tgt
                                df.at[idx, "Day"] = tgt_day
                                placed = True
                                moved_any = True
                                changed_any = True
                                break
                        if placed:
                            break

                if moved_any and df.loc[c_mask & (df["Merchandiser"] == low_merch)].empty:
                    improved = True

    if changed_any:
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

    # 'table' mode is only for the old per-pair setup: when the distance table was fetched up front
    # (build_osrm_matrix), looking hops up is instant and needs no extra requests.
    if road_engine == "osrm" and router_url and router_mode == "table" and _ROAD_MATRIX is None:
        # batch per day
        for (m, d), g in df.groupby(["Merchandiser", "Day"]):
            g = g.sort_values("Seq")
            pts = [(row.Lat, row.Long) for _, row in g.iterrows() if pd.notna(row.Lat) and pd.notna(row.Long)]
            hops = _osrm_table_diag_km(pts, router_url)
            idxs = g.index.tolist()
            # hop i is distance between stop i and i+1, assign to row i+1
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

    # home-base mode: first stop's hop starts at the base, and the last stop gets the drive back
    if {"BaseLat", "BaseLong"}.issubset(df.columns):
        df["ReturnKM"] = 0.0
        has = df[["Lat", "Long", "BaseLat", "BaseLong"]].notna().all(axis=1)
        first = df["PrevLat"].isna() & has
        for i in df.index[first]:
            df.at[i, "HopKM"] = dist_km(df.at[i, "BaseLat"], df.at[i, "BaseLong"], df.at[i, "Lat"], df.at[i, "Long"],
                                        model=distance_model, road_engine=road_engine, router_url=router_url)
        last_idx = df[has].groupby(["Merchandiser", "Day"])["Seq"].idxmax()
        for i in last_idx:
            df.at[i, "ReturnKM"] = dist_km(df.at[i, "Lat"], df.at[i, "Long"], df.at[i, "BaseLat"], df.at[i, "BaseLong"],
                                           model=distance_model, road_engine=road_engine, router_url=router_url)
        df["_LegKM"] = df["HopKM"] + df["ReturnKM"]
    else:
        df["_LegKM"] = df["HopKM"]

    day_km = df.groupby(["Merchandiser", "Day"], as_index=False)["_LegKM"].sum().rename(columns={"_LegKM": "DayKM"})
    df = df.drop(columns=["_LegKM"])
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
    min_gap_days: int = 0,
) -> pd.DataFrame:
    if sched_df is None or sched_df.empty:
        return sched_df

    cols = sched_df.columns
    df = sched_df.sort_values(["Merchandiser", "Day", "Seq"]).copy()

    out_rows = []

    for merch, g in df.groupby("Merchandiser"):
        # preserve this merch's original day order for index-based gap checks
        day_labels = sorted(g["Day"].unique().tolist())
        idx_of = {d: i for i, d in enumerate(day_labels)}

        bins = {d: [] for d in day_labels}
        loads = {d: 0.0 for d in day_labels}  # minutes per day we pack
        last_latlon = {d: (None, None) for d in day_labels}  # for adjacent scope
        last_idx_by_store: Dict[Tuple[str, str], int] = {}

        # seed last_idx_by_store with existing visits in original order
        for d in day_labels:
            for _, r in g[g["Day"] == d].sort_values("Seq").iterrows():
                key = (r.get("Store"), r.get("City"))
                last_idx_by_store[key] = idx_of[d]

        for _, r in g.iterrows():
            visit_minutes = float(pd.to_numeric(r.get("Duration", 0.0), errors="coerce") +
                                  pd.to_numeric(r.get("ActualTravel", 0.0), errors="coerce"))
            r_lat, r_lon = r.get("Lat", np.nan), r.get("Long", np.nan)
            key = (r.get("Store"), r.get("City"))

            placed = False
            for d in sorted(day_labels, key=lambda x: loads[x], reverse=True):
                # duplicate guard
                if any((x.get("Store"), x.get("City")) == key for x in bins[d]):
                    continue

                # gap guard
                if min_gap_days and key in last_idx_by_store:
                    if (idx_of[d] - last_idx_by_store[key]) < int(min_gap_days):
                        continue

                # capacity check
                if loads[d] + visit_minutes > daily_capacity:
                    continue

                # distance guard
                ok = True
                if max_km_same_day and max_km_same_day > 0 and pd.notna(r_lat) and pd.notna(r_lon):
                    if distance_scope == "all_day":
                        for x in bins[d]:
                            if all(pd.notna([x.get("Lat"), x.get("Long"), r_lat, r_lon])):
                                if dist_km(x["Lat"], x["Long"], r_lat, r_lon,
                                           model=distance_model, road_engine=road_engine, router_url=router_url) > max_km_same_day:
                                    ok = False; break
                    else:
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
                last_idx_by_store[key] = idx_of[d]
                placed = True
                break

            if not placed:
                # fallback: keep its original day (still enforce duplicate)
                d = r["Day"]
                if not any((x.get("Store"), x.get("City")) == key for x in bins[d]):
                    bins[d].append(r.to_dict())
                    loads[d] += visit_minutes
                    if pd.notna(r_lat) and pd.notna(r_lon):
                        last_latlon[d] = (float(r_lat), float(r_lon))
                    last_idx_by_store[key] = idx_of[d]

        # re-sequence within day and append
        for d in day_labels:
            # minimize zig-zag inside each day (respecting OSRM/haversine based on flags)
            _tmp = reorder_day_visits(bins[d], distance_model=distance_model, road_engine=road_engine, router_url=router_url)
            for i, rec in enumerate(_tmp, start=1):
                rec["Day"] = d
                rec["Seq"] = i
                out_rows.append(rec)

    packed = pd.DataFrame(out_rows)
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
    if "ReturnTravel" in sched_df.columns:   # home-base mode: drive back to the base
        scheduled_minutes += float(pd.to_numeric(sched_df["ReturnTravel"], errors="coerce").fillna(0.0).sum())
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
    p.add_argument("--strict_same_merch", action="store_true", help="No effect (stores are kept with one merchandiser unless --split_stores); kept for compatibility")
    p.add_argument("--split_stores", action="store_true",
                   help="Allow a store's visits to be shared between merchandisers (default: one merchandiser per store)")
    p.add_argument("--partial_stores", action="store_true",
                   help="If not all of a store's visits fit, schedule the ones that fit (default: skip the whole store)")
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
    p.add_argument("--fixed_strict_capacity", action="store_true", help="No effect: daily capacity is never exceeded; kept for compatibility")
    p.add_argument("--distance_scope", choices=["all_day", "adjacent"], default="all_day")
    p.add_argument("--fast", action="store_true", help="No effect; kept for compatibility")
    # road distance controls
    p.add_argument("--road_engine", choices=["none", "osrm"], default="none", help="Use road-network routing for distances")
    p.add_argument("--router_url", type=str, default="https://router.project-osrm.org", help="OSRM base URL")
    p.add_argument("--compress_days", action="store_true", help="After initial scheduling, fold each merch's visits into the fewest days possible without breaking capacity/distance rules.")
    p.add_argument("--router_mode", choices=["route","table"], default="route", help="Deprecated: ignored when road distances are fetched up front (always, with --road_engine osrm)")
    # NEW: minimum gap in workdays between visits to the same store
    p.add_argument("--min_gap_days", type=int, default=0, help="Minimum number of workday slots between two visits to the same (Store,City). 0 = disabled")

    p.add_argument("--home_base", choices=["none", "area"], default="none",
                   help="'area': group nearby cities into areas; each merchandiser stays in one area, starts and ends "
                        "every day at the area's base, and both home trips count as travel.")
    p.add_argument("--area_km", type=float, default=60.0,
                   help="Home-base mode: cities whose centres are within this distance form one area (in --units).")
    p.add_argument("--units", choices=["km", "mi"], default="km",
                   help="Distance unit for inputs (--max_km_same_day, --cluster_radius_km, --speed) and for the output report. "
                        "All internal calculations stay in km.")

    args = p.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s")

    # Inputs given in miles / mph are converted to km / km/h; everything below works in km.
    if args.units == "mi":
        args.max_km_same_day = args.max_km_same_day * KM_PER_MILE if args.max_km_same_day else args.max_km_same_day
        args.cluster_radius_km = args.cluster_radius_km * KM_PER_MILE if args.cluster_radius_km else args.cluster_radius_km
        args.speed = args.speed * KM_PER_MILE
        args.area_km = args.area_km * KM_PER_MILE
    to_unit = (1.0 / KM_PER_MILE) if args.units == "mi" else 1.0
    U = "mi" if args.units == "mi" else "km"
    UL = "Miles" if args.units == "mi" else "KM"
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

    if args.distance_model == "euclidean":
        print("ℹ️ Distance model 'euclidean' is computed as 'geodesic'.")
    if _SKIPPED_ROWS is not None and not _SKIPPED_ROWS.empty:
        print(f"⚠️ {len(_SKIPPED_ROWS)} input row(s) skipped: missing duration or frequency (see 'Skipped_Rows' sheet).")
    dup = df.groupby(["Store Name", "City"]).size()
    dup = dup[dup > 1]
    if not dup.empty:
        print(f"⚠️ {len(dup)} store name(s) appear on more than one row in the same city; each is planned as ONE store "
              f"(visits added up): " + "; ".join(f"{s_} ({c_})" for (s_, c_) in list(dup.index)[:5])
              + (" …" if len(dup) > 5 else ""))
    no_gps = int(df[["Lat", "Long"]].isna().any(axis=1).sum()) if {"Lat", "Long"}.issubset(df.columns) else len(df)
    if no_gps:
        print(f"⚠️ {no_gps} store row(s) have no GPS (Lat/Long): their travel counts as 0 and, with a max same-day "
              f"distance, they can't share a day with other stores.")

    area_bases = None
    if args.home_base == "area":
        if fixed_names:
            print("ℹ️ Home bases are not used with a fixed merchandiser pool; planning without them.")
        elif df[["Lat", "Long"]].notna().all(axis=1).sum() == 0:
            print("ℹ️ Home bases need store GPS (Lat/Long); planning without them.")
        else:
            df, area_bases = assign_areas(df, args.area_km)
            print(f"🏠 Home bases: {len(area_bases)} area(s), cities within {args.area_km * to_unit:.0f} {U} grouped:")
            for a, info in sorted(area_bases.items()):
                cities = ", ".join(info["cities"])
                print(f"   • {a}: {cities}  (base: {info['store']})")

    if args.road_engine == "osrm" and args.router_url:
        pts = df[["Lat", "Long"]].dropna().astype(float).itertuples(index=False, name=None)
        print(f"🛣️ Fetching road distances from OSRM ({args.router_url}) ...", flush=True)
        st_ = build_osrm_matrix(list(pts), args.router_url)
        print(f"🛣️ Road distance table: {st_['points']} locations, {st_['requests']} requests, "
              f"{st_['seconds']:.1f}s" + (f", ⚠️ {st_['failed_blocks']} block(s) failed" if st_['failed_blocks'] else ""),
              flush=True)

    sched, unsched, reason_totals = schedule_with_constraints(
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
        min_gap_days=args.min_gap_days,
        area_bases=area_bases,
        keep_store_together=not args.split_stores,
        partial_stores=args.partial_stores,
    )

    if args.compress_days and not sched.empty:
        sched = compress_days(
            sched,
            daily_capacity=args.daily_capacity,
            max_km_same_day=args.max_km_same_day,
            distance_scope=args.distance_scope,
            distance_model=args.distance_model,
            road_engine=args.road_engine,
            router_url=args.router_url,
            min_gap_days=args.min_gap_days,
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

    # Pretty print reason breakdown
    if reason_totals:
        print("\n❌ Why visits were dropped (first blocking reason per visit/store attempt):")
        for k, v in reason_totals.most_common():
            print(f"   - {k}: {v}")

    sched, day_km, merch_km = compute_day_km(sched, distance_model=args.distance_model, road_engine=args.road_engine, router_url=args.router_url, router_mode=args.router_mode)

    # backfill travel minutes from HopKM using --speed (if default_travel not set)
    if args.default_travel is None or float(args.default_travel) == 0.0:
        if "HopKM" in sched.columns:
            hop = pd.to_numeric(sched["HopKM"], errors="coerce").fillna(0.0)
            sched["ActualTravel"] = (hop / float(args.speed)) * 60.0
    if "ReturnKM" in sched.columns:   # home-base mode: drive back to the base after the last stop
        back = pd.to_numeric(sched["ReturnKM"], errors="coerce").fillna(0.0)
        if args.default_travel is None or float(args.default_travel) == 0.0:
            sched["ReturnTravel"] = (back / float(args.speed)) * 60.0
        else:
            sched["ReturnTravel"] = np.where(back > 0, float(args.default_travel), 0.0)

    sched["PerVisit_Minutes"] = pd.to_numeric(sched["Duration"], errors="coerce").fillna(0.0) + pd.to_numeric(sched.get("ActualTravel", 0.0), errors="coerce").fillna(0.0)
    if "ReturnTravel" in sched.columns:
        sched["PerVisit_Minutes"] += pd.to_numeric(sched["ReturnTravel"], errors="coerce").fillna(0.0)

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
    print(f"\n🚗 Total travel distance: {grand_total_km * to_unit:,.1f} {U}")
    if args.road_engine == "osrm" and _ROAD_MATRIX is not None:
        if _ROAD_MISSES:
            print(f"⚠️ {_ROAD_MISSES} distance lookups had no road route from OSRM; straight-line distance was used for those.")
        else:
            print("🛣️ All store-to-store distances used road distances from OSRM.")

    needed_sched, needed_total, sched_min, total_min = compute_effort_based_merchandisers(sched, unsched, daily_capacity=args.daily_capacity, workdays=args.workdays, weeks=args.weeks, default_travel=args.default_travel)
    peak_day_need = compute_peak_day_merch_need(daily_totals=daily_totals, daily_capacity=args.daily_capacity)

    print(f"\n🧮 Effort-based merchandisers (capacity={args.daily_capacity} min/day × {args.workdays} days × {args.weeks} weeks):")
    print(f"   • Global lower bound (scheduled only): {needed_sched}")
    if unsched is not None and not unsched.empty:
        print(f"   • Global lower bound (incl. unscheduled): {needed_total}")
    print(f"   • 📈 Peak-day concurrency need: {peak_day_need}")

    out_cols = ["Cluster", "Area", "City", "Store", "Merchandiser", "Day", "Seq", "Duration", "ActualTravel", "ReturnTravel",
                "PerVisit_Minutes", "Lat", "Long", "HopKM", "ReturnKM", "OverCapacity", "BaseLat", "BaseLong"]
    existing = [c for c in out_cols if c in sched.columns]
    sched_sorted = sched.sort_values(["Merchandiser", "Day", "Seq"]) if not sched.empty else sched

    # ensure Unscheduled has Reason column (already added)
    if unsched is None:
        unsched = pd.DataFrame(columns=["Store", "City", "Cluster", "Reason", "Duration", "Lat", "Long"])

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

    # Report distances in the chosen unit (km output is unchanged: HopKM / DayKM / TotalKM, sheets DailyKM / Weekly_KM)
    sched_out = (sched_sorted[existing] if not sched_sorted.empty else pd.DataFrame(columns=existing)).copy()
    if "HopKM" in sched_out.columns:
        sched_out["HopKM"] = pd.to_numeric(sched_out["HopKM"], errors="coerce") * to_unit
        sched_out = sched_out.rename(columns={"HopKM": f"Hop{UL}"})
    if "ReturnKM" in sched_out.columns:
        sched_out["ReturnKM"] = pd.to_numeric(sched_out["ReturnKM"], errors="coerce") * to_unit
        sched_out = sched_out.rename(columns={"ReturnKM": f"Return{UL}"})
    day_out = day_km.assign(DayKM=day_km["DayKM"] * to_unit).rename(columns={"DayKM": f"Day{UL}"})
    merch_out = merch_km.assign(TotalKM=merch_km["TotalKM"] * to_unit).rename(columns={"TotalKM": f"Total{UL}"})
    daily_sheet, weekly_sheet = f"Daily{UL}", f"Weekly_{UL}"

    def _write_report(xw):
        sched_out.to_excel(xw, index=False, sheet_name="Schedule")
        (daily_totals.assign(UtilizationPct=(daily_totals["DailyMinutes"] / float(args.daily_capacity)) * 100.0).sort_values(["Merchandiser", "Day"])).to_excel(xw, index=False, sheet_name="Summary")
        day_out.sort_values(["Merchandiser", "Day"]).to_excel(xw, index=False, sheet_name=daily_sheet)
        merch_out.sort_values("Merchandiser").to_excel(xw, index=False, sheet_name=weekly_sheet)
        workload_summary.sort_values("Merchandiser").to_excel(xw, index=False, sheet_name="Workload_Averages")
        effort_df.to_excel(xw, index=False, sheet_name="Effort_Summary")
        if unsched is not None and not unsched.empty:
            unsched.to_excel(xw, index=False, sheet_name="Unscheduled")
        if _SKIPPED_ROWS is not None and not _SKIPPED_ROWS.empty:
            _SKIPPED_ROWS.to_excel(xw, index=False, sheet_name="Skipped_Rows")

    try:
        with pd.ExcelWriter(args.output, engine="xlsxwriter") as xw:
            _write_report(xw)
    except Exception:
        with pd.ExcelWriter(args.output) as xw:
            _write_report(xw)

    print(f"\n📄 Schedule saved to {args.output} (sheets: Schedule, Summary, {daily_sheet}, {weekly_sheet}, Workload_Averages, Effort_Summary" + (", Unscheduled" if unsched is not None and not unsched.empty else "") + ")")


if __name__ == "__main__":
    main()
