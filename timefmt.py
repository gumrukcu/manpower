#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""US-style dates and times (12-hour clock with AM/PM) used everywhere in the app.

Dates/times are shown in the viewer's own time zone, as reported by their browser (computer clock).
If the browser doesn't report one, APP_TIMEZONE from Streamlit secrets or the environment is used
(an IANA name such as "America/New_York"); default US Eastern."""

from __future__ import annotations

import os
from datetime import datetime, time, timezone
from zoneinfo import ZoneInfo

DEFAULT_TZ = "America/New_York"


def browser_tz() -> ZoneInfo | None:
    """The time zone of the viewer's computer (Streamlit >= 1.43), or None."""
    try:
        import streamlit as st
        name = st.context.timezone
        # Some reruns (e.g. after st.rerun) arrive without it: remember the last one we saw.
        if name:
            st.session_state["_browser_tz"] = name
        else:
            name = st.session_state.get("_browser_tz")
        return ZoneInfo(name) if name else None
    except Exception:
        return None


def app_tz() -> ZoneInfo:
    tz = browser_tz()
    if tz is not None:
        return tz
    name = os.environ.get("APP_TIMEZONE")
    if not name:
        try:
            import streamlit as st
            name = st.secrets.get("APP_TIMEZONE") if st.secrets.load_if_toml_exists() else None
        except Exception:
            name = None
    try:
        return ZoneInfo(name or DEFAULT_TZ)
    except Exception:
        return ZoneInfo(DEFAULT_TZ)


def clock(t: datetime | time) -> str:
    """9:05 AM / 12:30 PM (no leading zero)."""
    h = t.hour % 12 or 12
    return f"{h}:{t.minute:02d} {'AM' if t.hour < 12 else 'PM'}"


def date_time(dt: datetime, with_zone: bool = True) -> str:
    """Dec 13, 2026 9:19 AM EST, in the viewer's time zone."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    local = dt.astimezone(app_tz())
    s = f"{local:%b} {local.day}, {local.year} {clock(local)}"
    zone = local.tzname() or ""
    if zone[:1] in "+-":          # zones without a common abbreviation (e.g. Istanbul) -> "GMT+3"
        h, m = int(zone[1:3]), int(zone[3:5] or 0)
        zone = f"GMT{zone[0]}{h}" + (f":{m:02d}" if m else "")
    return f"{s} {zone}" if with_zone else s


def now_text(with_zone: bool = False) -> str:
    return date_time(datetime.now(timezone.utc), with_zone=with_zone)


def iso_text(iso: str) -> str:
    """A database timestamp (ISO, UTC) as 'Dec 13, 2026 9:19 AM EST'."""
    try:
        return date_time(datetime.fromisoformat(str(iso).replace("Z", "+00:00")))
    except Exception:
        return str(iso)
