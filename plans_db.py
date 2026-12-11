#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Saved plans in Supabase (table public.plans, see supabase/schema.sql).

All calls go through the signed-in user's Supabase client, so the database's Row Level
Security only ever lets a user see and change their own plans. We never send a user_id:
the database fills it in from the login.
"""

from __future__ import annotations

import base64
from typing import List, Optional, Tuple

from user_auth import get_client

TABLE = "plans"
LIST_COLUMNS = "id,name,created_at,updated_at,units,input_filename,summary,params"


class SessionExpired(Exception):
    """The login token is no longer valid; the user has to log in again."""


def _table():
    return get_client().table(TABLE)


def _call(fn):
    try:
        return fn()
    except Exception as e:
        text = (getattr(e, "message", None) or str(e)).lower()
        code = str(getattr(e, "code", "") or "")
        if code in ("PGRST301", "PGRST302", "401") or "jwt" in text:
            raise SessionExpired() from e
        raise


def _b64(data: Optional[bytes]) -> Optional[str]:
    return base64.b64encode(data).decode("ascii") if data is not None else None


def _unb64(text: Optional[str]) -> Optional[bytes]:
    return base64.b64decode(text) if text else None


def save_plan(*, name: str, units: str, params: dict, summary: dict, input_filename: Optional[str],
              input_bytes: Optional[bytes], output_bytes: bytes, log_text: str = "") -> dict:
    row = {
        "name": name.strip()[:200] or "Untitled plan",
        "units": "mi" if units == "mi" else "km",
        "params": params,
        "summary": summary,
        "input_filename": input_filename,
        "input_xlsx_b64": _b64(input_bytes),
        "output_xlsx_b64": _b64(output_bytes),
        "log_text": log_text[-20000:] if log_text else None,
    }
    res = _call(lambda: _table().insert(row).execute())
    saved = res.data[0]
    return {k: saved.get(k) for k in ("id", "name", "created_at")}


def list_plans() -> List[dict]:
    res = _call(lambda: _table().select(LIST_COLUMNS).order("created_at", desc=True).execute())
    return res.data or []


def load_plan(plan_id: str) -> Tuple[dict, Optional[bytes], bytes]:
    """Returns (plan row without the files, input xlsx bytes, output xlsx bytes)."""
    res = _call(lambda: _table().select(LIST_COLUMNS + ",input_xlsx_b64,output_xlsx_b64,log_text")
                .eq("id", plan_id).limit(1).execute())
    if not res.data:
        raise LookupError("Plan not found (it may have been deleted).")
    row = res.data[0]
    return row, _unb64(row.pop("input_xlsx_b64", None)), _unb64(row.pop("output_xlsx_b64", None))


def rename_plan(plan_id: str, new_name: str) -> None:
    name = new_name.strip()[:200]
    if not name:
        raise ValueError("Name can't be empty.")
    _call(lambda: _table().update({"name": name}).eq("id", plan_id).execute())


def delete_plan(plan_id: str) -> None:
    _call(lambda: _table().delete().eq("id", plan_id).execute())
