#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""US-style dates and times (12-hour clock with AM/PM) used everywhere in the app.

Dates/times are shown in one time zone: APP_TIMEZONE from Streamlit secrets or the environment
(an IANA name such as "America/New_York" or "America/Chicago"); default US Eastern."""

from __future__ import annotations

import os
from datetime import datetime, time, timezone
from zoneinfo import ZoneInfo

DEFAULT_TZ = "America/New_York"


def app_tz() -> ZoneInfo:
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
    """Dec 13, 2026 9:19 AM EST, in the app's time zone."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    local = dt.astimezone(app_tz())
    s = f"{local:%b} {local.day}, {local.year} {clock(local)}"
    return f"{s} {local.tzname()}" if with_zone else s


def now_text(with_zone: bool = False) -> str:
    return date_time(datetime.now(timezone.utc), with_zone=with_zone)


def iso_text(iso: str) -> str:
    """A database timestamp (ISO, UTC) as 'Dec 13, 2026 9:19 AM EST'."""
    try:
        return date_time(datetime.fromisoformat(str(iso).replace("Z", "+00:00")))
    except Exception:
        return str(iso)
