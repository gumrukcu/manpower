# Merchandiser Scheduling App – User Guide

## Overview
The Merchandiser Scheduling App helps you automatically plan store visits for your merchandisers.  
It takes your store list, visit frequencies, and capacity constraints, and produces an optimized schedule with clusters, assigned merchandisers, and routes.

You upload your store data, choose your scheduling preferences, and the app outputs a ready-to-use Excel file with your optimized plan.

---

## 1. Input Data
You need an Excel file with these columns (names must match exactly):

| Column Name | Description |
|-------------|-------------|
| **City** | City of the store |
| **Store Name** | The store's name. *City + Store Name* identifies a store (see the rules below) |
| **Estimated Duration In a store** | Minutes spent in the store per visit |
| **Frequency** | Visits per week, or per month with *Frequency Period* = month |
| **Lat**, **Long** *(optional)* | Store coordinates (decimal degrees). Strongly recommended |
| **Frequency Period** *(optional)* | `week` or `month` per row; otherwise the sidebar's *Default frequency period* is used |
| **Cluster** *(optional)* | Your own cluster/region numbers; if present, the app doesn't calculate clusters |

💡 Stores without Lat/Long are put in the cluster of their city, their travel counts as 0, and with a max same-day distance they can't share a day with other stores. Rows with no duration or no frequency are skipped and listed in the **Skipped_Rows** sheet.

---

## 2. Main Settings

| Setting | Description |
|---------|-------------|
| **Distance Unit** | Kilometers or Miles (`--units km\|mi`). Speed, max same-day distance, cluster radius and area size are entered in this unit, and the output reports distances in it (`HopMiles`, `DailyMiles`, `Weekly_Miles` when Miles is selected). Calculations run in km internally. |
| **Weeks / Workdays** | Number of weeks to plan, and working days per week (1–7) |
| **Daily Capacity** | Working minutes per merchandiser per day (visits + travel, incl. home trips). Never exceeded |
| **Avg speed** | Travel time = distance ÷ this speed |
| **Fixed travel minutes per hop** | Optional: use a fixed travel time per stop instead of distance ÷ speed |
| **Max distance between same-day visits** | Stores on the same day of one merchandiser must be within this distance (see *Distance scope*) |
| **Keep each store with one merchandiser** | On (default): all visits to a store are done by the same merchandiser. Off (`--split_stores`): visits may be shared |
| **If a store's visits don't all fit** | *Skip the whole store* (default) or *Schedule the visits that fit* (`--partial_stores`) |
| **Cluster mode / KMeans k / Radius** *(Advanced settings)* | How stores are grouped into clusters, which sets the order in which they're planned (never who serves a store). KMeans k blank = √(number of stores) |
| **Distance model** | *haversine* (sphere, fast) or *geodesic* (Earth's real shape). Both are straight-line distances |
| **Distance scope** | *all_day*: every pair of same-day stores within the max distance; *adjacent*: only consecutive stops |
| **Default frequency period / Weeks per month** | Whether *Frequency* is per week or per month, and how many weeks a month has (4.345) |
| **Fixed merch pool** | Optional: plan with exactly N merchandisers (or given names); what doesn't fit is unscheduled |
| **Road engine** | *none* (straight-line) or *osrm* (road distances from an OSRM server) |
| **Home base / Area size** | See *Home base (areas)* below |
| **Advanced settings** | A collapsed section at the bottom of the sidebar: Clustering, haversine cache precision, verbose logs, random seed (used by KMeans). The defaults apply while it's closed |

> **Hidden in the web UI for now:** *Compress days*, *Merge underutilized* and *Minimum gap between same-store visits* have known bugs (they can exceed daily capacity, break weekly frequency or drop visits). The web app hides them and runs with them off. To show them, start the app with `SHOW_EXPERIMENTAL=1`. The CLI flags still exist.

---

## 3. How Scheduling Works
1. **Load data:** reads the Excel and reports skipped rows, duplicate store names and stores without GPS.
2. **Clusters / areas:** groups stores into clusters (and areas, with home bases).
3. **Visits to plan:** works out how many visits each store needs in each week.
4. **Assign:** places each store's visits on a merchandiser's days, respecting all limits; hires a new merchandiser when nobody can take them (unless the pool is fixed).
5. **Route:** orders each day's stops to keep driving short.
6. **Output:** writes the Excel and the summary.

### Rules the planner always applies
The app's **ℹ️ How it works** tab shows these rules filled in with the current settings, plus a *Why this result* section for the open plan (team size, where the time goes, visit days, and what to change for unscheduled visits).

These are built in (no setting), so you know exactly what the planner does:

1. **Daily capacity is never exceeded.** Visit minutes + travel (incl. home trips) stay within *Daily Capacity* for every merchandiser-day.
2. **A store is never visited twice on the same day.**
3. **Visits stay in their week, on the same weekdays every week, spread evenly over the whole plan.** A store with *n* visits a week keeps the same weekdays every week. Those weekdays are chosen so the gaps between consecutive visits are as even as possible, *counting across the weekend into the next week*. With 5 workdays:
   - 2×/week: 2–3 workdays apart, i.e. Mon/Wed, Mon/Thu, Tue/Thu, Tue/Fri or Wed/Fri. **Never Mon/Fri**, because Fri → next Mon would be only 1 day.
   - 3×/week: e.g. Mon/Wed/Fri.
   - 1×/week: the same weekday every week.

   If a store's weekly count varies (e.g. Frequency 1.5), visits in the same week are at least ⌊workdays ÷ n⌋ days apart. More visits per week than workdays can't all fit: the extra ones are unscheduled with reason *more visits per week than workdays*.
4. **Weekly frequency is split evenly over the weeks; monthly visits are spaced evenly over the plan.** Monthly visits = round(frequency × weeks ÷ weeks per month). This can round to 0 for short plans, and the log says so. A monthly store gets at most one visit a week, always on the same weekday, in evenly spaced weeks, *counting across the end of the plan into the next one*. In a 4-week plan, 2×/month means weeks 1 + 3 or 2 + 4 (never 1 + 4). The planner picks which weeks and weekday, so the weeks stay equally busy. With *Keep each store with one merchandiser* off, each monthly store's weeks are fixed up front instead (still evenly spaced). A store with more monthly visits than weeks gets some weeks twice.
   - **Whole-pattern check:** the planner tries every allowed weekday (or week) pattern of a store as a whole, busiest days first, before giving up on a merchandiser. One full day doesn't block a pattern that would fit.
5. **Each store starts on its own weekday.** The first preferred weekday comes from the store's name, so stores don't all pile onto Monday.
6. **Fill busy days first.** Within a visit's allowed days, the planner prefers days the merchandiser already works, to keep days full and the team small.
7. **Choosing a merchandiser:** the one who can take the most of the store's visits, then the one who adds the fewest minutes, then the one whose busiest day stays lightest. If nobody can take them all, a new merchandiser is opened (not with a fixed pool).
8. **Planning order:** stores are planned cluster by cluster, and within a cluster in the order of the Excel rows. Changing the row order can change the plan.
9. **A store is City + Store Name.** Two rows with the same name in the same city are planned as one store: their visits add up, and the log warns about it.
10. **Unscheduled visits always have a reason**, shown in the *Unscheduled* sheet and in the app. Examples: no capacity left, too far from the day's other stops, visit longer than a workday, more visits per week than workdays.
11. **Route order:** each day starts with the stop nearest the home base (or the day's centre). It then goes to the nearest next stop, followed by one improvement pass. If that order would be longer than the order the visits were planned in, the planned order is kept. The route is good, but not guaranteed to be the shortest possible.
12. **Travel time = distance ÷ Avg speed** (or the fixed minutes per hop). Without home bases the first stop of the day has 0 travel.
13. **Home bases** (when on): each area's base is its most central store. A store too far for a day trip from there gets a merchandiser based at that store.

---

## 4. Output Excel
The output Excel file contains 4 sheets:

### Schedule
| Cluster | City | Store | Merchandiser | Day | Seq | Duration | ActualTravel | PerVisit_Minutes | Lat | Long | HopKM |
|---------|------|-------|--------------|-----|-----|----------|--------------|------------------|-----|------|-------|

- **Seq** = Visit order in the day
- **HopKM** = Distance from previous stop

### Summary
- Minutes worked per merchandiser per day
- Utilization % of daily capacity

### DailyKM
- Kilometers traveled per merchandiser per day

### Weekly_KM
- Total kilometers traveled per merchandiser per week

---

## Home base (areas)
**Merchandiser home base → Auto per area** (the default in the web app; `--home_base area` in the CLI) makes travel realistic:
- **Areas:** cities whose centres are within the **Area size** (default 60 km / 37 mi; `--area_km`) are grouped into one area, e.g. Gaziantep + Kilis.
- **One area per merchandiser:** a merchandiser only serves stores in their own area. Merchandisers are named after the area: `Gaziantep-1`, `Gaziantep-2`, …
- **Home base:** each area's base is its most central store, so it's a real, reachable place. Every day starts and ends there.
- **Home trips count:** the drive from the base to the first store and the drive back after the last store are part of the day's travel time and distance. They're included in the capacity check, utilization and km totals.
- **Far-away stores:** if a store is too far for any merchandiser in its area to reach and come back within a day, a new merchandiser is based at that store (e.g. in Anamur, 170 km from Mersin). The log names these.
- **Output:** the Schedule sheet gets `Area`, `ReturnTravel`, `ReturnKM`/`ReturnMiles`, `BaseLat` and `BaseLong`. The first stop's `HopKM` and `ActualTravel` are the drive from the base. On the map, bases show as 🏠 and home trips as dashed lines. The itinerary shows **Drive home** and **Back at base**.

Choose **None** to plan as before: days start at the first store and end at the last one.
Home bases are not used together with a fixed merchandiser pool (`--merch_count` / `--merch_names`).

---

## Map view (web app)
After you run the scheduler, open the **🗺️ Map** tab. You can also load a schedule Excel you generated earlier with **Load a schedule file**.

- **Filters:** week, day, merchandisers, city, cluster, and stores (a dropdown you can type in to search; pick one or more).
- **Routes view (default):** each merchandiser's route is drawn in its own colour, with numbered stops in visit order. Every leg has a direction arrow. Hover a leg to see *Stop 2 → Stop 3*, the two store names, distance, travel minutes and leave/arrive times. Click a stop to see its details. Works for one day or all days; pick one day or one merchandiser for the clearest picture.
- **Store coverage view:** each store is one dot, coloured by its merchandiser and sized by number of visits.
- **Summary numbers** for the current filters: visits, stores, merchandisers, travel distance, average day utilization.
- **Itinerary table** below the map with arrival times (set **Day starts at**), downloadable as CSV.
- **Map style:** Light, Streets or Satellite. There's a fullscreen button, and the layer menu shows or hides individual merchandisers.

The map needs internet access in the browser (map tiles and the Leaflet library load from public CDNs).

---

## 5. Example Run
```bash
python3 scheduler.py --input "Stores.xlsx" --output "Schedule.xlsx" \
    --weeks 4 --workdays 5 --daily_capacity 480 --speed 30 \
    --max_km_same_day 50 --home_base area --area_km 60 --verbose
```

---

## 6. Tips for Best Results
- Always provide accurate **Lat/Long** for better distance calculations.
- Set **daily capacity** to match real working hours (e.g., 480 minutes for 8 hours).
- If your regions are far apart, use **cluster_mode radius** with a sensible `cluster_radius_km`.
- Use **Home base → Auto per area** so travel from home counts and merchandisers stay in one area.
- Use **Road engine → osrm** for real road distances.

---

## User accounts & saved plans (Supabase)
With Supabase configured, users log in with email and password, every plan they run is saved automatically, and **📁 My plans** lets them open, rename, download or delete their plans. Each user only ever sees their own plans: the database enforces this with Row Level Security.
Without Supabase settings the app runs in **local mode** (no login, nothing saved), the same as before.

By default, **accounts are created by the administrator** (you) and the app sends no emails. The login page only has **Log in**. Users can change their own password from **🔑 Password** at the top of the app.

**One-time setup**
1. In Supabase, open **SQL Editor**, paste [`supabase/schema.sql`](supabase/schema.sql) and click **Run**.
2. **Authentication → Sign In / Providers**: turn off **Allow new users to sign up** and **Confirm email**.
3. Add the two settings:
   - **Locally:** copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and fill it in. That file is git-ignored.
   - **Streamlit Cloud:** go to **App → Settings → Secrets** and paste the same lines.
   ```toml
   SUPABASE_URL = "https://<project-ref>.supabase.co"
   SUPABASE_ANON_KEY = "<anon / publishable key>"
   ```
   Never use the `service_role` / secret key in the app.

**Managing users (Supabase → Authentication → Users)**
- **Add a client:** **Add user → Create new user**. Enter their email and a temporary password, tick **Auto Confirm User**, then **Create user**. Send them the app link and the password, ideally through different channels.
- **Reset a forgotten password:** in **SQL Editor**, run this with their email and a new temporary password:
  ```sql
  update auth.users
     set encrypted_password = extensions.crypt('NEW-TEMP-PASSWORD', extensions.gen_salt('bf'))
   where email = 'client@example.com';
  ```
  They can then change it themselves from **🔑 Password**.
- **Remove access:** **⋯ → Delete user**. ⚠️ This also deletes all of that user's saved plans.

**Optional: self sign-up and password-reset emails.** Add `ALLOW_SIGNUP = true` and/or `ALLOW_PASSWORD_RESET_EMAIL = true` to the secrets, and turn the matching options on in Supabase. These need Supabase to send email. To send from your own address (e.g. FieldPie), set up **custom SMTP** in Supabase first. For the reset email, the template must include the 6-digit code `{{ .Token }}`.

Note: a login lasts for the browser session. Refreshing the page asks the user to log in again.
