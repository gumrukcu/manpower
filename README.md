# Merchandiser Scheduling App – User Guide

## Overview
The Merchandiser Scheduling App helps you automatically plan store visits for your merchandisers.  
It takes your store list, visit frequencies, and capacity constraints, and produces an optimized schedule with clusters, assigned merchandisers, and routes.

You upload your store data, choose your scheduling preferences, and the app outputs a ready-to-use Excel file with your optimized plan.

---

## 1. Input Data
You’ll need an Excel file with at least the following columns:

| Column Name | Description |
|-------------|-------------|
| **City** | Name of the city where the store is located |
| **Store Name** | The store’s name |
| **Lat** | Store latitude (decimal degrees) |
| **Long** | Store longitude (decimal degrees) |
| **Estimated Duration In a store** | Time spent in store (minutes) |
| **Estimated Travel Time** *(optional)* | Fixed travel time if not calculating from distances |
| **Frequency per week** | Number of visits required per week |
| **Cluster** *(optional)* | Predefined cluster IDs if you don’t want the app to calculate them |

💡 **Tip:** If `Lat` and `Long` are missing, the system will group them by city.

---

## 2. Main Settings
When you start the scheduler, you can adjust the following:

| Setting | Description |
|---------|-------------|
| **Distance Unit** | Kilometers or Miles (`--units km\|mi`). Speed, max same-day distance and cluster radius are entered in this unit, and the output reports distances in it (`HopMiles`, `DailyMiles`, `Weekly_Miles` when Miles is selected). Calculations run in km internally. |
| **Weeks** | Number of weeks to plan for |
| **Workdays** | Number of working days per week (1–7) |
| **Daily Capacity** | Total available working minutes per merchandiser per day |
| **Average Speed (km/h)** | Used for calculating travel time from distances |
| **Default Travel Minutes** | Fixed travel time for each hop (overrides calculated travel time) |
| **Max KM Same Day** | Maximum allowed distance between any two stops in the same day |
| **Strict Same Merchandiser** | If on, the same store will always be visited by the same merchandiser |
| **Cluster Mode** | How to group stores:  |
| | - **KMeans** = Group by similar location automatically  |
| | - **Radius** = Group by maximum distance between stores |
| **KMeans k** | If using KMeans, number of clusters. Leave blank for automatic calculation |
| **Cluster Radius KM** | If using Radius mode, maximum distance in km between stores in a cluster |
| **Distance Model** | How distances are measured:  |
| | - **Haversine** = More accurate on Earth’s curve  |
| | - **Euclidean** = Straight-line “as the crow flies” |
| **Frequency is Total** | Treat the frequency column as total visits instead of weekly |
| **Merge Utilization Threshold** | Merge merchandisers with less daily work than this percentage |
| **Merge Across Clusters** | Allow merging of merchandisers even if they work in different clusters |
| **Verbose Mode** | Show detailed scheduling logs |

> **Hidden in the web UI for now:** *Compress days*, *Merge underutilized* and *Minimum gap between same-store visits* have known bugs (they can exceed daily capacity, break weekly frequency or drop visits). The web app hides them and runs with them off. To show them, start the app with `SHOW_EXPERIMENTAL=1`. The CLI flags still exist.

---

## 3. How Scheduling Works
1. **Load Data** → Reads your Excel file and prepares store details.
2. **Cluster Stores** → Groups stores into geographical clusters.
3. **Assign Merchandisers** → Allocates visits to merchandisers based on capacity and constraints.
4. **Optimize** → Merges underutilized merchandisers if desired.
5. **Output** → Creates an Excel file with:
   - **Schedule**: All store visits, ordered by merchandiser, day, and sequence
   - **Summary**: Workload per day and utilization
   - **DailyKM**: Travel distance per day
   - **Weekly_KM**: Total travel distance per merchandiser per week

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
python3 scheduler.py     --input "Coverage_Max.xlsx"     --output "Schedule.xlsx"     --weeks 1     --workdays 6     --daily_capacity 480     --cluster_mode radius     --cluster_radius_km 100     --distance_model haversine     --max_km_same_day 100     --merge_utilization_threshold 0.3     --merge_cross_cluster     --verbose
```

---

## 6. Tips for Best Results
- Always provide accurate **Lat/Long** for better distance calculations.
- Set **daily capacity** to match real working hours (e.g., 480 minutes for 8 hours).
- If your regions are far apart, use **cluster_mode radius** with a sensible `cluster_radius_km`.
- Use **merge_utilization_threshold** to avoid part-time merchandisers unless needed.
- Use **strict_same_merch** if you want consistent store-merchandiser relationships.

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
