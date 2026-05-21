from base64 import b64encode
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components


def inject_global_styles():
    st.markdown(
        "<link rel='stylesheet' href='https://cdn.jsdelivr.net/npm/tailwindcss@2.2.19/dist/tailwind.min.css'>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<link rel='stylesheet' href='https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css'>",
        unsafe_allow_html=True,
    )

    css = """
    <style>
    :root{
      --bg:#f8fafc;
      --surface:#ffffff;
      --muted:#6b7280;
      --accent-start:#0ea5e9;
      --accent-end:#7c3aed;
      --radius:12px;
      --shadow: 0 6px 24px rgba(15,23,42,0.06);
      --glass: rgba(255,255,255,0.7);
      --transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    }
    html,body {height:100%;background:linear-gradient(180deg,var(--bg),#ffffff);}
    .app-header{display:flex;align-items:center;gap:12px;padding:12px;border-radius:16px;border:1px solid rgba(15,23,42,0.08);background:var(--surface);box-shadow:var(--shadow);transition:var(--transition);flex-wrap:wrap;}
    .app-title{font-size:20px;font-weight:700;margin:0;letter-spacing:-0.5px;}
    .app-sub{color:var(--muted);font-size:12px;margin:2px 0 0 0;}
    .app-card{background:var(--surface);border-radius:var(--radius);padding:18px;margin:12px 0;box-shadow:var(--shadow);transition:var(--transition)}
    .icon-wrap{display:inline-flex;align-items:center;justify-content:center;width:40px;height:40px;border-radius:10px;background:linear-gradient(90deg,var(--accent-start),var(--accent-end));color:white;transition:var(--transition);font-weight:700;font-size:18px;}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def set_theme_client(theme: str = "light"):
    safe = "dark" if theme == "dark" else "light"
    components.html(f"<script>document.documentElement.setAttribute('data-theme','{safe}');</script>", height=0)


def render_theme_toggle(key: str = "theme_toggle"):
    dark = st.session_state.get("dark_mode", False)
    new = st.checkbox("Theme sombre", value=dark, key=key)
    if new != dark:
        st.session_state["dark_mode"] = new
        set_theme_client("dark" if new else "light")


def render_header(title: str, subtitle: str = None, right_html: str = None, show_logo: bool = True):
    root = Path(__file__).resolve().parents[1]
    png_path = root / "assets" / "images" / "Logo.png"
    svg_path = root / "assets" / "images" / "Logo.svg"

    if show_logo and png_path.exists():
        try:
            encoded = b64encode(png_path.read_bytes()).decode("ascii")
            logo_html = (
                f"<img src='data:image/png;base64,{encoded}' alt='logo' "
                "style='width:44px;height:44px;border-radius:12px;object-fit:cover'/>"
            )
        except Exception:
            logo_html = ""
    elif show_logo and svg_path.exists():
        try:
            encoded = b64encode(svg_path.read_text(encoding="utf-8").encode("utf-8")).decode("ascii")
            logo_html = (
                f"<img src='data:image/svg+xml;base64,{encoded}' alt='logo' "
                "style='width:44px;height:44px;border-radius:12px;object-fit:cover'/>"
            )
        except Exception:
            logo_html = ""
    else:
        logo_html = ""

    html = f"""
        <div class='app-header'>
            {f"<div class='icon-wrap'>{logo_html}</div>" if logo_html else ''}
            <div class='flex flex-col'>
                <div class='app-title'>{title}</div>
                <div class='app-sub'>{subtitle or ''}</div>
            </div>
            <div class='ml-auto flex items-center gap-3'>
                {right_html or ''}
            </div>
        </div>
    """
    st.markdown(html, unsafe_allow_html=True)

    try:
        render_theme_toggle()
    except Exception:
        pass


def page_card_start():
    st.markdown("<div class='app-card'>", unsafe_allow_html=True)


def page_card_end():
    st.markdown("</div>", unsafe_allow_html=True)


def icon_html(name: str, label: str = None, size: int = 18, fill: str = "#0d6efd") -> str:
    icons = {
        "pokemon": f"<i class='fas fa-bolt' style='font-size:{size}px;color:{fill}'></i>",
        "sonar": f"<i class='fas fa-wave-square' style='font-size:{size}px;color:{fill}'></i>",
    }
    svg = icons.get(name, "")
    if label:
        return f"<span style='display:inline-flex;align-items:center;gap:8px'>{svg}<span style='font-size:13px;color:var(--muted)'>{label}</span></span>"
    return svg
