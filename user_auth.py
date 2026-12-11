#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""User accounts with Supabase Auth: sign up, log in, forgot password, log out.

Configuration (never commit real values):
  .streamlit/secrets.toml  (or Streamlit Cloud -> Settings -> Secrets)
      SUPABASE_URL = "https://<project>.supabase.co"
      SUPABASE_ANON_KEY = "<anon / publishable key>"
Environment variables with the same names also work.

If neither is set, the app runs in "local mode": no accounts and nothing is saved.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import streamlit as st

MIN_PASSWORD_LEN = 8
_SESSION_KEYS = ("sb_client", "sb_user", "reset_email")


# ---------- configuration ----------

def supabase_settings() -> Tuple[Optional[str], Optional[str]]:
    url = key = None
    try:
        # load_if_toml_exists() checks quietly; reading st.secrets directly would show a
        # red "No secrets found" box on the page when there is no secrets file (local mode).
        if st.secrets.load_if_toml_exists():
            url = st.secrets.get("SUPABASE_URL")
            key = st.secrets.get("SUPABASE_ANON_KEY")
    except Exception:  # malformed secrets file: fall back to environment variables
        pass
    return (url or os.environ.get("SUPABASE_URL"), key or os.environ.get("SUPABASE_ANON_KEY"))


def accounts_enabled() -> bool:
    url, key = supabase_settings()
    return bool(url and key)


def get_client():
    """One Supabase client per browser session; it carries that user's login token,
    so every database call runs as that user (and Row Level Security applies)."""
    if "sb_client" not in st.session_state:
        from supabase import ClientOptions, create_client
        url, key = supabase_settings()
        st.session_state["sb_client"] = create_client(
            url, key, options=ClientOptions(persist_session=False, auto_refresh_token=True, flow_type="implicit"))
    return st.session_state["sb_client"]


def current_user() -> Optional[dict]:
    return st.session_state.get("sb_user")


def _set_user(user) -> None:
    st.session_state["sb_user"] = {"id": str(user.id), "email": user.email}


def logout(message: Optional[str] = None) -> None:
    client = st.session_state.get("sb_client")
    if client is not None:
        try:
            client.auth.sign_out()
        except Exception:
            pass
    # forget everything belonging to this user in this browser session
    for k in list(st.session_state.keys()):
        if k in _SESSION_KEYS or str(k).startswith(("last_", "plan_", "myplans_")):
            del st.session_state[k]
    if message:
        st.session_state["auth_notice"] = message


def _error_text(e: Exception) -> str:
    msg = getattr(e, "message", None) or str(e)
    low = msg.lower()
    if "invalid login credentials" in low:
        return "Email or password is incorrect."
    if "email not confirmed" in low:
        return "Please confirm your email first. Check your inbox for the confirmation link."
    if "rate limit" in low or "too many" in low:
        return "Too many attempts. Please wait a few minutes and try again."
    if "token has expired" in low or ("invalid" in low and ("otp" in low or "token" in low)):
        return "The code is wrong or has expired. Request a new one."
    return msg


# ---------- screens ----------

def require_login() -> Optional[dict]:
    """Returns the signed-in user, or shows the login screen and stops the page.
    Returns None in local mode (accounts not configured)."""
    if not accounts_enabled():
        return None
    user = current_user()
    if user:
        return user
    _render_auth_page()
    st.stop()


def render_user_badge(user: dict) -> None:
    c1, c2 = st.columns([6, 1])
    c1.markdown(f'<p class="small-muted" style="text-align:right;margin-top:8px">Signed in as <b>{user["email"]}</b></p>',
                unsafe_allow_html=True)
    if c2.button("Log out", use_container_width=True):
        logout("You have been logged out.")
        st.rerun()


def _render_auth_page() -> None:
    _, mid, _ = st.columns([1, 1.3, 1])
    with mid:
        st.markdown('<div class="title"><h1 style="text-align:center">Smart Merchandiser Planner</h1>'
                    '<p class="small-muted" style="text-align:center">Sign in to create, save and revisit your plans.</p></div>',
                    unsafe_allow_html=True)
        notice = st.session_state.pop("auth_notice", None)
        if notice:
            st.info(notice)
        t_login, t_signup, t_reset = st.tabs(["Log in", "Create account", "Forgot password"])
        with t_login:
            _login_form()
        with t_signup:
            _signup_form()
        with t_reset:
            _reset_form()


def _login_form() -> None:
    with st.form("login_form"):
        email = st.text_input("Email", key="login_email")
        password = st.text_input("Password", type="password", key="login_password")
        ok = st.form_submit_button("Log in", type="primary", use_container_width=True)
    if ok:
        if not email or not password:
            st.error("Enter your email and password.")
            return
        try:
            res = get_client().auth.sign_in_with_password({"email": email.strip(), "password": password})
            _set_user(res.user)
            st.rerun()
        except Exception as e:
            st.error(_error_text(e))


def _signup_form() -> None:
    with st.form("signup_form"):
        email = st.text_input("Email", key="signup_email")
        p1 = st.text_input("Password", type="password", key="signup_password",
                           help=f"At least {MIN_PASSWORD_LEN} characters.")
        p2 = st.text_input("Repeat password", type="password", key="signup_password2")
        ok = st.form_submit_button("Create account", type="primary", use_container_width=True)
    if ok:
        if not email or "@" not in email:
            st.error("Enter a valid email address.")
            return
        if len(p1) < MIN_PASSWORD_LEN:
            st.error(f"Password must be at least {MIN_PASSWORD_LEN} characters.")
            return
        if p1 != p2:
            st.error("Passwords don't match.")
            return
        try:
            res = get_client().auth.sign_up({"email": email.strip(), "password": p1})
            if res.session is not None and res.user is not None:  # email confirmation is off
                _set_user(res.user)
                st.rerun()
            st.success("Account created. We sent a confirmation link to your email. "
                       "Confirm it, then log in on the **Log in** tab.")
        except Exception as e:
            st.error(_error_text(e))


def _reset_form() -> None:
    st.caption("We'll email you a 6-digit code. Enter it below with your new password.")
    with st.form("reset_request_form"):
        email = st.text_input("Email", key="reset_email_input")
        send = st.form_submit_button("Send code", use_container_width=True)
    if send:
        if not email or "@" not in email:
            st.error("Enter a valid email address.")
        else:
            try:
                get_client().auth.reset_password_for_email(email.strip())
                st.session_state["reset_email"] = email.strip()
                st.success("If an account exists for this email, a code is on its way.")
            except Exception as e:
                st.error(_error_text(e))

    if st.session_state.get("reset_email"):
        with st.form("reset_confirm_form"):
            code = st.text_input("6-digit code", max_chars=10, key="reset_code")
            p1 = st.text_input("New password", type="password", key="reset_password")
            p2 = st.text_input("Repeat new password", type="password", key="reset_password2")
            ok = st.form_submit_button("Set new password", type="primary", use_container_width=True)
        if ok:
            if len(p1) < MIN_PASSWORD_LEN:
                st.error(f"Password must be at least {MIN_PASSWORD_LEN} characters.")
                return
            if p1 != p2:
                st.error("Passwords don't match.")
                return
            try:
                client = get_client()
                res = client.auth.verify_otp({"email": st.session_state["reset_email"],
                                              "token": code.strip(), "type": "recovery"})
                client.auth.update_user({"password": p1})
                _set_user(res.user)
                st.session_state.pop("reset_email", None)
                st.rerun()
            except Exception as e:
                st.error(_error_text(e))
