"""Streamlit web application for Customer Churn Prediction."""

from html import escape
from pathlib import Path
import sys

import streamlit as st

# Ensure project root is importable regardless of current working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.prediction import (
    DEFAULT_THRESHOLD,
    INTERNET_SERVICE_ADDONS,
    MODEL_PATH,
    SAMPLE_PROFILES,
    get_top_risk_drivers,
    get_valid_categories,
    load_model,
    predict_churn,
)

GITHUB_REPO_URL = "https://github.com/Awel-dev/customer-churn-prediction"
DATASET_URL = "https://www.kaggle.com/datasets/blastchar/telco-customer-churn"

GITHUB_ICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="15" height="15" '
    'viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">'
    '<path d="M12 .297c-6.63 0-12 5.373-12 12 0 5.303 3.438 9.8 8.205 11.385'
    '.6.113.82-.258.82-.577 0-.285-.01-1.04-.015-2.04-3.338.724-4.042-1.61'
    '-4.042-1.61C4.422 18.07 3.633 17.7 3.633 17.7c-1.087-.744.084-.729.084'
    '-.729 1.205.084 1.838 1.236 1.838 1.236 1.07 1.835 2.809 1.305 3.495.998'
    '.108-.776.417-1.305.76-1.605-2.665-.3-5.466-1.332-5.466-5.93 0-1.31'
    '.465-2.38 1.235-3.22-.135-.303-.54-1.523.105-3.176 0 0 1.005-.322 3.3'
    ' 1.23.96-.267 1.98-.399 3-.405 1.02.006 2.04.138 3 .405 2.28-1.552'
    ' 3.285-1.23 3.285-1.23.645 1.653.24 2.873.12 3.176.765.84 1.23 1.91'
    ' 1.23 3.22 0 4.61-2.805 5.625-5.475 5.92.42.36.81 1.096.81 2.22 0'
    ' 1.606-.015 2.896-.015 3.286 0 .315.21.69.825.57C20.565 22.092 24'
    ' 17.592 24 12.297c0-6.627-5.373-12-12-12"/></svg>'
)

DATASET_ICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="15" height="15" '
    'viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<ellipse cx="12" cy="5" rx="9" ry="3"/>'
    '<path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/>'
    '<path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/></svg>'
)

DEFAULT_FORM_VALUES = {
    "gender": "Male",
    "SeniorCitizen": "No",
    "Partner": "No",
    "Dependents": "No",
    "tenure": 12,
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "MonthlyCharges": 75.50,
    "TotalCharges": 906.00,
    "auto_total_charges": False,
    "manual_tenure": False,
}

ADDON_LABELS = {
    "OnlineSecurity": "Online Security",
    "OnlineBackup": "Online Backup",
    "DeviceProtection": "Device Protection",
    "TechSupport": "Tech Support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming Movies",
}

CONTRACT_DISPLAY = {
    "Month-to-month": "Monthly",
    "One year": "1 Year",
    "Two year": "2 Year",
}

INTERNET_DISPLAY = {
    "Fiber optic": "Fiber optic",
    "DSL": "DSL",
    "No": "None",
}


def _build_theme_css(dark_mode: bool) -> str:
    """Build cohesive light/dark CSS tokens matching the navy card design."""
    if dark_mode:
        t = {
            "bg": "#0b1120",
            "sidebar_bg": "#111827",
            "card_bg": "#151f33",
            "soft_bg": "#1e293b",
            "border": "#2a3750",
            "border_strong": "#3b4d6e",
            "text": "#f1f5f9",
            "muted": "#94a3b8",
            "accent": "#2563eb",
            "accent_hover": "#1d4ed8",
            "accent_text": "#ffffff",
            "tab_active": "#60a5fa",
            "tab_inactive": "#cbd5e1",
            "info_bg": "rgba(59, 130, 246, 0.16)",
            "info_border": "rgba(96, 165, 250, 0.40)",
            "info_text": "#dbeafe",
            "warn_bg": "rgba(245, 158, 11, 0.16)",
            "warn_border": "rgba(251, 191, 36, 0.40)",
            "warn_text": "#fef3c7",
            "low_bg": "rgba(16, 185, 129, 0.16)",
            "low_border": "rgba(16, 185, 129, 0.35)",
            "low_text": "#6ee7b7",
            "low_pill_bg": "rgba(16, 185, 129, 0.20)",
            "high_bg": "rgba(239, 68, 68, 0.16)",
            "high_border": "rgba(239, 68, 68, 0.35)",
            "high_text": "#fca5a5",
            "high_pill_bg": "rgba(239, 68, 68, 0.20)",
            "gauge_track": "#24324a",
            "marker": "#e2e8f0",
            "driver_pos": "#f87171",
            "driver_neg": "#34d399",
            "btn_bg": "#1e293b",
            "btn_hover": "#27354c",
            "slider_track": "#2c3d59",
        }
    else:
        t = {
            "bg": "#f6f7fb",
            "sidebar_bg": "#f2f4fa",
            "card_bg": "#ffffff",
            "soft_bg": "#eef1f7",
            "border": "#e2e6f0",
            "border_strong": "#cbd2e1",
            "text": "#0f172a",
            "muted": "#5b6579",
            "accent": "#0b2c82",
            "accent_hover": "#12399c",
            "accent_text": "#ffffff",
            "tab_active": "#0b2c82",
            "tab_inactive": "#475569",
            "info_bg": "#eff6ff",
            "info_border": "#bfdbfe",
            "info_text": "#1e3a8a",
            "warn_bg": "#fffbeb",
            "warn_border": "#fde68a",
            "warn_text": "#92400e",
            "low_bg": "#d5faec",
            "low_border": "#a7f3d0",
            "low_text": "#065f46",
            "low_pill_bg": "#c8f7e6",
            "high_bg": "#fee2e2",
            "high_border": "#fecaca",
            "high_text": "#991b1b",
            "high_pill_bg": "#fde2e2",
            "gauge_track": "#e2e6f0",
            "marker": "#334155",
            "driver_pos": "#dc2626",
            "driver_neg": "#059669",
            "btn_bg": "#ffffff",
            "btn_hover": "#f1f4fa",
            "slider_track": "#dce1ed",
        }

    return f"""
<style>
/* App & sidebar surfaces */
.stApp, [data-testid="stAppViewContainer"] {{
    background-color: {t["bg"]} !important;
    color: {t["text"]} !important;
}}
[data-testid="stHeader"] {{
    background: transparent !important;
    height: 2.75rem !important;
}}
[data-testid="stSidebar"] {{
    background-color: {t["sidebar_bg"]} !important;
    border-right: 1px solid {t["border"]} !important;
}}
[data-testid="stSidebar"] * {{
    color: {t["text"]};
}}
.block-container {{
    padding-top: 3.4rem !important;
    padding-bottom: 2rem !important;
    max-width: 1280px;
}}

/* Header text & links inside unified bordered header card */
.top-title {{
    font-size: 1.52rem;
    font-weight: 700;
    color: {t["text"]};
    line-height: 1.22;
    margin: 0 0 0.18rem 0;
    letter-spacing: -0.015em;
}}
.top-subtitle {{
    font-size: 0.87rem;
    color: {t["muted"]};
    margin: 0;
}}
.header-links {{
    display: flex;
    align-items: center;
    justify-content: flex-end;
    gap: 0.5rem;
    flex-wrap: nowrap;
}}
.pill-link {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 0.42rem;
    height: 2.25rem;
    padding: 0 0.85rem;
    border-radius: 9px;
    border: 1px solid {t["border_strong"]};
    background: {t["btn_bg"]};
    color: {t["text"]} !important;
    text-decoration: none !important;
    font-size: 0.82rem;
    font-weight: 600;
    white-space: nowrap;
    box-sizing: border-box;
    transition: background 0.15s ease, border-color 0.15s ease;
}}
.pill-link:hover {{
    background: {t["btn_hover"]};
    border-color: {t["accent"]};
}}
/* Right-aligned compact theme toggle sitting cleanly above the header card */
.st-key-theme_toggle {{
    display: flex !important;
    justify-content: flex-end !important;
    align-self: flex-end !important;
    margin-left: auto !important;
    width: fit-content !important;
    margin-bottom: 0.15rem !important;
}}
.st-key-theme_toggle > div,
.st-key-theme_toggle div[data-testid="stButton"] {{
    width: fit-content !important;
    display: flex !important;
    justify-content: flex-end !important;
    margin-left: auto !important;
}}
.st-key-theme_toggle button {{
    width: auto !important;
    min-width: 2.5rem !important;
    height: 2.1rem !important;
    min-height: 2.1rem !important;
    padding: 0 0.72rem !important;
    border-radius: 999px !important;
    font-size: 0.92rem !important;
}}
/* Balanced inner padding inside the header card so buttons never touch edges */
.st-key-card_header {{
    padding: 0.9rem 1.15rem 1.05rem 1.15rem !important;
}}
.st-key-card_header .header-links {{
    padding: 0 0.1rem 0.1rem 0.2rem;
}}
.sidebar-link {{
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    margin-top: 0.28rem;
    font-size: 0.80rem;
    font-weight: 600;
    color: {t["muted"]} !important;
    text-decoration: none !important;
}}
.sidebar-link:hover {{
    color: {t["accent"]} !important;
}}

/* Explicit card styling via Streamlit container keys (100% reliable in Streamlit 1.69) */
[class*="st-key-card_"] {{
    background-color: {t["card_bg"]} !important;
    border: 1px solid {t["border"]} !important;
    border-radius: 14px !important;
    box-shadow: none !important;
}}
/* Also soften any nested border wrapper inside cards */
div[data-testid="stVerticalBlockBorderWrapper"],
div[data-testid="stVerticalBlockBorderWrapper"] > div {{
    border-color: {t["border"]} !important;
    box-shadow: none !important;
}}
/* Subtle dividers & expanders in both light and dark mode */
hr, [data-testid="stSidebar"] hr {{
    border-color: {t["border"]} !important;
    opacity: 1 !important;
}}
[data-testid="stExpander"],
[data-testid="stExpander"] > details,
[data-testid="stExpander"] details > summary {{
    border-color: {t["border"]} !important;
    background-color: transparent !important;
    color: {t["text"]} !important;
    box-shadow: none !important;
}}
[data-testid="stExpander"] {{
    border: 1px solid {t["border"]} !important;
    border-radius: 10px !important;
}}
[data-testid="stExpander"] > details {{
    border: none !important;
}}
[data-testid="stExpander"] details > summary:hover {{
    color: {t["text"]} !important;
    background: rgba(148, 163, 184, 0.08) !important;
}}
[data-testid="stExpander"] svg {{
    fill: {t["muted"]} !important;
    color: {t["muted"]} !important;
}}
/* Hide Streamlit's built-in Deploy button cleanly */
[data-testid="stAppDeployButton"],
.stAppDeployButton {{
    display: none !important;
}}
/* Ensure toolbar text (Rerun / Always rerun) stays legible in dark mode */
[data-testid="stToolbar"] button,
[data-testid="stToolbar"] span,
[data-testid="stStatusWidget"] {{
    color: {t["muted"]} !important;
}}

/* Card headers */
.card-head {{
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 0.75rem;
    flex-wrap: wrap;
    margin-bottom: 0.7rem;
}}
.card-title {{
    font-size: 1.0rem;
    font-weight: 650;
    color: {t["text"]};
    margin: 0;
}}
.card-meta {{
    font-size: 0.78rem;
    color: {t["muted"]};
    margin: 0;
}}

/* Field labels */
label[data-testid="stWidgetLabel"] p {{
    font-size: 0.82rem !important;
    font-weight: 650 !important;
    color: {t["text"]} !important;
}}

/* Segmented control: outer wrapper holds label cleanly ABOVE the pill tray */
[data-testid="stButtonGroup"] {{
    display: block !important;
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
    width: 100% !important;
}}
[data-testid="stButtonGroup"] > label[data-testid="stWidgetLabel"] {{
    display: block !important;
    margin-bottom: 0.32rem !important;
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
}}
/* Only the inner button container becomes the rounded pill tray */
[data-testid="stButtonGroup"] > div:last-child {{
    display: flex !important;
    flex-wrap: nowrap !important;
    align-items: stretch !important;
    background: {t["soft_bg"]} !important;
    border: 1px solid {t["border_strong"]} !important;
    border-radius: 9px !important;
    padding: 3px !important;
    gap: 3px !important;
    width: 100% !important;
    box-sizing: border-box !important;
}}
[data-testid="stButtonGroup"] > div:last-child > button {{
    flex: 1 1 0 !important;
    min-width: 0 !important;
    border: none !important;
    border-radius: 6px !important;
    background: transparent !important;
    color: {t["muted"]} !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    padding: 0.42rem 0.55rem !important;
    min-height: 2.15rem !important;
    white-space: nowrap !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
    justify-content: center !important;
    transition: background 0.15s ease, color 0.15s ease;
}}
[data-testid="stButtonGroup"] > div:last-child > button:hover:not(:disabled) {{
    color: {t["text"]} !important;
    background: rgba(148, 163, 184, 0.16) !important;
}}
[data-testid="stButtonGroup"] > div:last-child > button[aria-pressed="true"],
[data-testid="stButtonGroup"] > div:last-child > button[aria-checked="true"],
[data-testid="stButtonGroup"] > div:last-child > button[data-testid="stBaseButton-segmented_controlActive"] {{
    background: {t["accent"]} !important;
    color: {t["accent_text"]} !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.18) !important;
}}
[data-testid="stButtonGroup"] > div:last-child > button[aria-pressed="true"] p,
[data-testid="stButtonGroup"] > div:last-child > button[aria-checked="true"] p,
[data-testid="stButtonGroup"] > div:last-child > button[data-testid="stBaseButton-segmented_controlActive"] p {{
    color: {t["accent_text"]} !important;
    font-weight: 700 !important;
}}
/* Tasteful muted look for locked/disabled controls */
[data-testid="stButtonGroup"] > div:last-child > button:disabled,
[data-testid="stButtonGroup"] > div:last-child > button:disabled[aria-pressed="true"],
[data-testid="stButtonGroup"] > div:last-child > button:disabled[aria-checked="true"] {{
    background: {t["border"]} !important;
    color: {t["muted"]} !important;
    box-shadow: none !important;
    opacity: 0.85 !important;
    cursor: not-allowed !important;
}}
[data-testid="stButtonGroup"] > div:last-child > button:disabled p {{
    color: {t["muted"]} !important;
    font-weight: 600 !important;
}}
/* Subtle expander inside Service Subscriptions card */
div[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stExpander"] {{
    border: 1px solid {t["border"]} !important;
    border-radius: 9px !important;
    background: transparent !important;
    margin-top: 0.45rem !important;
}}
div[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stExpander"] summary p {{
    font-size: 0.80rem !important;
    font-weight: 600 !important;
    color: {t["muted"]} !important;
}}

/* Tenure pill badge & slider accent */
.tenure-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: -0.25rem;
}}
.tenure-label {{
    font-size: 0.82rem;
    font-weight: 650;
    color: {t["text"]};
}}
.tenure-pill {{
    font-size: 0.78rem;
    font-weight: 700;
    color: {t["text"]};
    background: {t["soft_bg"]};
    border: 1px solid {t["border"]};
    border-radius: 7px;
    padding: 0.16rem 0.55rem;
}}
div[data-testid="stSlider"] div[role="slider"],
div[data-baseweb="slider"] div[role="slider"] {{
    background-color: {t["accent"]} !important;
    border-color: {t["accent"]} !important;
}}
/* Replace Streamlit's default red slider track/fill & floating number */
div[data-testid="stSlider"] div[data-baseweb="slider"] > div > div {{
    background-color: {t["slider_track"]} !important;
}}
div[data-testid="stSlider"] div[data-baseweb="slider"] > div > div > div {{
    background-color: {t["accent"]} !important;
    background: {t["accent"]} !important;
}}
div[data-testid="stSlider"] [data-testid="stSliderThumbValue"] {{
    display: none !important;
}}
div[data-testid="stSlider"] [data-testid="stSliderTickBarMin"],
div[data-testid="stSlider"] [data-testid="stSliderTickBarMax"] {{
    color: {t["muted"]} !important;
}}
/* Match checkbox accent to theme navy/blue instead of default red */
div[data-testid="stCheckbox"] label span[role="checkbox"][aria-checked="true"],
div[data-testid="stCheckbox"] input:checked + div {{
    background-color: {t["accent"]} !important;
    border-color: {t["accent"]} !important;
}}
div[data-testid="stCheckbox"] label p {{
    color: {t["text"]} !important;
    font-size: 0.84rem !important;
}}
/* Clean themed number inputs & selectboxes (fixes white boxes in dark mode) */
div[data-testid="stNumberInput"] div[data-testid="stNumberInputContainer"],
div[data-testid="stNumberInput"] > div,
div[data-testid="stNumberInput"] input,
div[data-testid="stNumberInput"] div[data-baseweb="input"],
div[data-testid="stNumberInput"] div[data-baseweb="base-input"],
div[data-testid="stNumberInput"] button {{
    background-color: {t["soft_bg"]} !important;
    color: {t["text"]} !important;
    border-color: {t["border"]} !important;
}}
div[data-testid="stNumberInput"] div[data-testid="stNumberInputContainer"],
div[data-testid="stNumberInput"] > div {{
    border: 1px solid {t["border_strong"]} !important;
    border-radius: 9px !important;
    overflow: hidden !important;
}}
div[data-testid="stNumberInput"] input:disabled {{
    color: {t["muted"]} !important;
    -webkit-text-fill-color: {t["muted"]} !important;
    opacity: 0.85 !important;
}}
div[data-testid="stNumberInput"] svg {{
    fill: {t["text"]} !important;
    color: {t["text"]} !important;
}}
div[data-testid="stSelectbox"] div[data-baseweb="select"],
div[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
div[data-testid="stSelectbox"] div[data-baseweb="select"] span,
div[data-testid="stSelectbox"] div[data-baseweb="select"] input {{
    background-color: {t["soft_bg"]} !important;
    color: {t["text"]} !important;
    border-color: {t["border_strong"]} !important;
}}
div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {{
    border: 1px solid {t["border_strong"]} !important;
    border-radius: 9px !important;
}}
div[data-testid="stSelectbox"] svg {{
    fill: {t["muted"]} !important;
    color: {t["muted"]} !important;
}}
/* Subtle border on sidebar & secondary buttons in dark mode */
div[data-testid="stSidebar"] button[kind="secondary"] {{
    border-color: {t["border_strong"]} !important;
}}
/* Dropdown menu popover matches active theme */
div[data-baseweb="popover"] ul[role="listbox"],
div[data-baseweb="popover"] li[role="option"] {{
    background-color: {t["card_bg"]} !important;
    color: {t["text"]} !important;
}}
div[data-baseweb="popover"] li[role="option"]:hover,
div[data-baseweb="popover"] li[aria-selected="true"] {{
    background-color: {t["soft_bg"]} !important;
}}
/* Theme-aware inline code badges (fixes invisible `0.50` pill in dark mode) */
.stApp code, [data-testid="stSidebar"] code {{
    background-color: {t["soft_bg"]} !important;
    color: {t["text"]} !important;
    border: 1px solid {t["border"]} !important;
    border-radius: 6px !important;
    padding: 0.08rem 0.36rem !important;
    font-size: 0.85em !important;
}}
/* Override root Streamlit border CSS custom properties for inner containers */
:root {{
    --primary-color: {t["accent"]};
    --border-color: {t["border"]};
}}

/* Sidebar KPI grid */
.kpi-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.5rem;
    margin-top: 0.45rem;
}}
.kpi-box {{
    padding: 0.6rem 0.72rem;
    border-radius: 10px;
    border: 1px solid {t["border"]};
    background: {t["card_bg"]};
}}
.kpi-label {{
    font-size: 0.68rem;
    font-weight: 700;
    color: {t["muted"]};
    text-transform: uppercase;
    letter-spacing: 0.04em;
}}
.kpi-value {{
    font-size: 1.08rem;
    font-weight: 700;
    color: {t["text"]};
    margin-top: 0.12rem;
}}

/* Buttons */
div.stButton > button[kind="secondary"] {{
    background-color: {t["btn_bg"]} !important;
    color: {t["text"]} !important;
    border: 1px solid {t["border_strong"]} !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}}
div.stButton > button[kind="secondary"]:hover {{
    background-color: {t["btn_hover"]} !important;
    border-color: {t["accent"]} !important;
}}
div.stButton > button[kind="tertiary"] {{
    color: {t["text"]} !important;
    font-weight: 600 !important;
}}

/* Result card: pill badge, alert banner, gauge, probability tiles */
.result-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin-bottom: 0.1rem;
}}
.risk-pill {{
    display: inline-block;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    font-size: 0.70rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}}
.risk-low {{
    background: {t["low_pill_bg"]};
    color: {t["low_text"]};
    border: 1px solid {t["low_border"]};
}}
.risk-high {{
    background: {t["high_pill_bg"]};
    color: {t["high_text"]};
    border: 1px solid {t["high_border"]};
}}
.result-banner {{
    border-radius: 10px;
    padding: 0.85rem 1rem;
    margin: 0.75rem 0 0.95rem 0;
    border: 1px solid transparent;
}}
.banner-low {{
    background: {t["low_bg"]};
    border-color: {t["low_border"]};
    color: {t["low_text"]};
}}
.banner-high {{
    background: {t["high_bg"]};
    border-color: {t["high_border"]};
    color: {t["high_text"]};
}}
.banner-title {{
    font-size: 0.94rem;
    font-weight: 700;
    margin: 0 0 0.18rem 0;
}}
.banner-sub {{
    font-size: 0.80rem;
    margin: 0;
    opacity: 0.92;
}}

.gauge-wrap {{
    margin: 0.4rem 0 1rem 0;
}}
.gauge-top {{
    display: flex;
    justify-content: space-between;
    font-size: 0.78rem;
    color: {t["muted"]};
    margin-bottom: 0.35rem;
}}
.gauge-top strong {{
    color: {t["text"]};
}}
.gauge-track {{
    position: relative;
    height: 11px;
    border-radius: 999px;
    background: {t["gauge_track"]};
}}
.gauge-fill-low {{
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #059669 0%, #0d9488 100%);
}}
.gauge-fill-high {{
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #f59e0b 0%, #dc2626 100%);
}}
.gauge-marker {{
    position: absolute;
    top: -4px;
    bottom: -4px;
    width: 3px;
    border-radius: 2px;
    background: {t["marker"]};
}}
.gauge-legend {{
    display: flex;
    justify-content: space-between;
    font-size: 0.72rem;
    color: {t["muted"]};
    margin-top: 0.32rem;
}}

.prob-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.65rem;
    margin: 0.35rem 0 1.05rem 0;
}}
.prob-tile {{
    background: {t["soft_bg"]};
    border: 1px solid {t["border"]};
    border-radius: 10px;
    padding: 0.85rem 0.9rem;
}}
.prob-label {{
    font-size: 0.70rem;
    font-weight: 700;
    color: {t["muted"]};
    text-transform: uppercase;
    letter-spacing: 0.05em;
}}
.prob-value {{
    font-size: 1.75rem;
    font-weight: 750;
    color: {t["text"]};
    line-height: 1.15;
    margin-top: 0.18rem;
}}

/* Top Risk Drivers */
.driver-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.65rem;
    font-size: 0.83rem;
    padding: 0.34rem 0;
    border-bottom: 1px solid {t["border"]};
}}
.driver-row:last-child {{
    border-bottom: none;
}}
.driver-name {{
    color: {t["text"]};
    min-width: 0;
    word-break: break-word;
}}
.driver-pos {{
    font-weight: 700;
    color: {t["driver_pos"]};
    font-variant-numeric: tabular-nums;
    flex-shrink: 0;
    white-space: nowrap;
}}
.driver-neg {{
    font-weight: 700;
    color: {t["driver_neg"]};
    font-variant-numeric: tabular-nums;
    flex-shrink: 0;
    white-space: nowrap;
}}

/* Tabs — reliable selectors for Streamlit 1.69 light & dark mode */
[data-testid="stTabs"] [role="tablist"],
div[data-baseweb="tab-list"] {{
    gap: 0.75rem !important;
    border-bottom: 1px solid {t["border"]} !important;
    margin-bottom: 0.85rem !important;
}}
[data-testid="stTabs"] [role="tab"],
button[data-baseweb="tab"] {{
    background: transparent !important;
    border: none !important;
    padding-bottom: 0.55rem !important;
}}
[data-testid="stTabs"] [role="tab"] p,
[data-testid="stTabs"] [role="tab"] span,
button[data-baseweb="tab"] p {{
    font-weight: 600 !important;
    font-size: 0.92rem !important;
    color: {t["tab_inactive"]} !important;
}}
[data-testid="stTabs"] [role="tab"]:hover p,
[data-testid="stTabs"] [role="tab"]:hover span,
button[data-baseweb="tab"]:hover p {{
    color: {t["text"]} !important;
}}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] p,
[data-testid="stTabs"] [role="tab"][aria-selected="true"] span,
button[data-baseweb="tab"][aria-selected="true"] p {{
    color: {t["tab_active"]} !important;
    font-weight: 700 !important;
}}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{
    background-color: {t["tab_active"]} !important;
}}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {{
    border-bottom: 2px solid {t["tab_active"]} !important;
}}
/* Crisp text & table borders inside Business Guide cards (never overrides buttons/banners) */
[class*="st-key-card_guide_"] [data-testid="stMarkdownContainer"] p,
[class*="st-key-card_guide_"] [data-testid="stMarkdownContainer"] li,
[class*="st-key-card_guide_"] [data-testid="stMarkdownContainer"] td,
[class*="st-key-card_guide_"] [data-testid="stMarkdownContainer"] th {{
    color: {t["text"]} !important;
}}
[class*="st-key-card_guide_"] table,
[class*="st-key-card_guide_"] th,
[class*="st-key-card_guide_"] td {{
    border-color: {t["border"]} !important;
}}
[class*="st-key-card_guide_"] [data-testid="stCaptionContainer"] p {{
    color: {t["muted"]} !important;
}}

/* Business guide step grid */
.step-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.75rem;
    margin: 0.6rem 0 0.25rem 0;
}}
@media (max-width: 780px) {{
    .step-grid {{
        grid-template-columns: 1fr;
    }}
}}
.step-box {{
    padding: 0.9rem 1rem;
    border-radius: 10px;
    border: 1px solid {t["border"]};
    background: {t["soft_bg"]};
}}
.step-num {{
    font-size: 0.70rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: {t["accent"]};
    margin-bottom: 0.25rem;
}}
.step-title {{
    font-size: 0.95rem;
    font-weight: 650;
    color: {t["text"]};
    margin-bottom: 0.25rem;
}}
.step-desc {{
    font-size: 0.83rem;
    color: {t["muted"]};
    margin: 0;
}}

/* Horizontal scroll safety for Business Guide Markdown tables */
[class*="st-key-card_guide_"] table {{
    display: block !important;
    width: 100% !important;
    overflow-x: auto !important;
    -webkit-overflow-scrolling: touch !important;
    border-collapse: collapse !important;
}}
[class*="st-key-card_guide_"] th,
[class*="st-key-card_guide_"] td {{
    white-space: nowrap !important;
    padding: 0.45rem 0.65rem !important;
}}

/* Theme-aware Streamlit alerts (fixes white-on-pale-blue st.info in dark mode) */
div[data-testid="stAlert"] {{
    border-radius: 10px !important;
    border: 1px solid {t["info_border"]} !important;
    background-color: {t["info_bg"]} !important;
    color: {t["info_text"]} !important;
}}
div[data-testid="stAlert"] [data-testid="stAlertContentInfo"],
div[data-testid="stAlert"] [data-testid="stAlertContentInfo"] p,
div[data-testid="stAlert"] [data-testid="stAlertContentInfo"] strong {{
    color: {t["info_text"]} !important;
}}
div[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) {{
    background-color: {t["warn_bg"]} !important;
    border-color: {t["warn_border"]} !important;
}}
div[data-testid="stAlert"] [data-testid="stAlertContentWarning"],
div[data-testid="stAlert"] [data-testid="stAlertContentWarning"] p,
div[data-testid="stAlert"] [data-testid="stAlertContentWarning"] strong {{
    color: {t["warn_text"]} !important;
}}
div[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) {{
    background-color: {t["high_bg"]} !important;
    border-color: {t["high_border"]} !important;
}}
div[data-testid="stAlert"] [data-testid="stAlertContentError"],
div[data-testid="stAlert"] [data-testid="stAlertContentError"] p,
div[data-testid="stAlert"] [data-testid="stAlertContentError"] strong {{
    color: {t["high_text"]} !important;
}}
div[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) {{
    background-color: {t["low_bg"]} !important;
    border-color: {t["low_border"]} !important;
}}
div[data-testid="stAlert"] [data-testid="stAlertContentSuccess"],
div[data-testid="stAlert"] [data-testid="stAlertContentSuccess"] p,
div[data-testid="stAlert"] [data-testid="stAlertContentSuccess"] strong {{
    color: {t["low_text"]} !important;
}}
div[data-testid="stAlert"] div[data-testid="stMarkdownContainer"] p,
div[data-testid="stAlert"] div[data-testid="stMarkdownContainer"] strong {{
    color: inherit !important;
}}
/* Also style explicit alert container inner background in Streamlit 1.69 */
div[data-testid="stAlertContainer"] {{
    background-color: transparent !important;
    border: none !important;
}}
div[data-baseweb="select"] > div {{
    background-color: {t["soft_bg"]} !important;
    border-color: {t["border"]} !important;
    border-radius: 10px !important;
    color: {t["text"]} !important;
}}

/* Prevent horizontal page wobble on mobile/small viewports */
[data-testid="stAppViewContainer"] {{
    overflow-x: clip !important;
}}

/* Tablet breakpoint (<= 1024px) */
@media (max-width: 1024px) {{
    .block-container {{
        padding-left: 1.15rem !important;
        padding-right: 1.15rem !important;
    }}
    .header-links {{
        justify-content: flex-start !important;
        flex-wrap: wrap !important;
    }}
    .prob-value {{
        font-size: 1.5rem !important;
    }}
}}

/* Mobile & small-screen breakpoint (<= 640px) */
@media (max-width: 640px) {{
    .block-container {{
        padding-top: 3.1rem !important;
        padding-left: 0.75rem !important;
        padding-right: 0.75rem !important;
        padding-bottom: 1.5rem !important;
    }}
    .top-title {{
        font-size: 1.24rem !important;
    }}
    .top-subtitle {{
        font-size: 0.80rem !important;
    }}
    .header-links {{
        justify-content: flex-start !important;
        flex-wrap: wrap !important;
        gap: 0.45rem !important;
        margin-top: 0.45rem !important;
    }}
    .pill-link {{
        height: 2.05rem !important;
        padding: 0 0.7rem !important;
        font-size: 0.78rem !important;
    }}
    .st-key-theme_toggle button {{
        width: auto !important;
        min-width: 2.4rem !important;
        height: 2.0rem !important;
        min-height: 2.0rem !important;
    }}
    /* Stack card title and meta cleanly instead of colliding */
    .card-head {{
        flex-direction: column !important;
        align-items: flex-start !important;
        gap: 0.12rem !important;
        margin-bottom: 0.55rem !important;
    }}
    .card-title {{
        font-size: 0.96rem !important;
    }}
    /* Tighter vertical gaps when Streamlit stacks columns on phones */
    [data-testid="stHorizontalBlock"] {{
        gap: 0.65rem !important;
    }}
    /* Keep segmented control labels readable (no "Fiber op...") on narrow phones */
    [data-testid="stButtonGroup"] > div:last-child {{
        flex-wrap: wrap !important;
    }}
    [data-testid="stButtonGroup"] > div:last-child > button {{
        flex: 1 1 auto !important;
        font-size: 0.78rem !important;
        padding: 0.38rem 0.5rem !important;
        min-height: 2.05rem !important;
        white-space: nowrap !important;
    }}
    /* Smooth horizontal scroll for tabs on narrow phones */
    [data-testid="stTabs"] [role="tablist"],
    div[data-baseweb="tab-list"] {{
        overflow-x: auto !important;
        overflow-y: hidden !important;
        flex-wrap: nowrap !important;
        -webkit-overflow-scrolling: touch !important;
        scrollbar-width: none !important;
        gap: 0.5rem !important;
    }}
    [data-testid="stTabs"] [role="tablist"]::-webkit-scrollbar {{
        display: none !important;
    }}
    [data-testid="stTabs"] [role="tab"],
    button[data-baseweb="tab"] {{
        flex-shrink: 0 !important;
        white-space: nowrap !important;
    }}
    [data-testid="stTabs"] [role="tab"] p,
    [data-testid="stTabs"] [role="tab"] span,
    button[data-baseweb="tab"] p {{
        font-size: 0.84rem !important;
    }}
    /* Compact KPI & probability tiles */
    .prob-grid {{
        gap: 0.45rem !important;
    }}
    .prob-tile {{
        padding: 0.68rem 0.72rem !important;
    }}
    .prob-value {{
        font-size: 1.42rem !important;
    }}
    .result-head {{
        flex-wrap: wrap !important;
    }}
    .driver-row {{
        font-size: 0.80rem !important;
    }}
    /* Compact Business Guide tables on phones */
    [class*="st-key-card_guide_"] th,
    [class*="st-key-card_guide_"] td {{
        font-size: 0.78rem !important;
        padding: 0.38rem 0.5rem !important;
    }}
}}

/* Extra-small phones (<= 380px) */
@media (max-width: 380px) {{
    .prob-grid {{
        grid-template-columns: 1fr !important;
    }}
    .kpi-grid {{
        grid-template-columns: 1fr !important;
    }}
}}
</style>
"""


@st.cache_resource
def load_cached_model():
    """Load the saved Scikit-learn pipeline once per server session."""
    return load_model(MODEL_PATH)


def _apply_profile(profile: dict) -> None:
    """Copy a customer profile into Streamlit session state."""
    for key, value in DEFAULT_FORM_VALUES.items():
        if key in ("auto_total_charges", "manual_tenure"):
            st.session_state[key] = False
        elif key == "SeniorCitizen":
            raw = profile.get("SeniorCitizen", value)
            st.session_state[key] = "Yes" if raw in (1, "1", "Yes", True) else "No"
        else:
            st.session_state[key] = profile.get(key, value)
    t_val = int(st.session_state["tenure"])
    st.session_state["tenure_value"] = t_val
    st.session_state["tenure_slider"] = min(t_val, 72)
    st.session_state["tenure_manual"] = t_val


def _init_session_state() -> None:
    """Initialize default widget and theme values on first load."""
    if "dark_mode" not in st.session_state:
        st.session_state["dark_mode"] = False
    for key, value in DEFAULT_FORM_VALUES.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if "tenure_value" not in st.session_state:
        t_val = int(st.session_state["tenure"])
        st.session_state["tenure_value"] = t_val
        st.session_state["tenure_slider"] = min(t_val, 72)
        st.session_state["tenure_manual"] = t_val


def _sync_tenure_from_slider() -> None:
    val = int(st.session_state["tenure_slider"])
    st.session_state["tenure_value"] = val
    st.session_state["tenure_manual"] = val
    st.session_state["tenure"] = val


def _sync_tenure_from_manual() -> None:
    val = int(st.session_state["tenure_manual"])
    st.session_state["tenure_value"] = val
    st.session_state["tenure_slider"] = min(val, 72)
    st.session_state["tenure"] = val


def _sanitize_option(key: str, options: list[str]) -> None:
    """Ensure session state value stays valid when dependent options change."""
    if st.session_state.get(key) not in options:
        st.session_state[key] = options[0]


def _render_threshold_gauge(churn_prob: float, threshold: float, is_churn: bool) -> None:
    """Render a clean horizontal probability bar with a threshold tick mark."""
    pct = min(max(churn_prob * 100.0, 0.0), 100.0)
    thresh_pct = min(max(threshold * 100.0, 0.0), 100.0)
    fill_class = "gauge-fill-high" if is_churn else "gauge-fill-low"
    st.markdown(
        f"""
        <div class="gauge-wrap">
            <div class="gauge-top">
                <span>Churn: <strong>{pct:.1f}%</strong></span>
                <span>Threshold: <strong>{thresh_pct:.0f}%</strong></span>
            </div>
            <div class="gauge-track">
                <div class="{fill_class}" style="width: {pct:.1f}%;"></div>
                <div class="gauge-marker" style="left: calc({thresh_pct:.1f}% - 1.5px);"></div>
            </div>
            <div class="gauge-legend">
                <span>0% (Stay)</span>
                <span>50%</span>
                <span>100% (Leave)</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_business_guide() -> None:
    """Render the Problem & Business Value documentation tab."""
    with st.container(border=True, key="card_guide_1"):
        st.markdown(
            '<div class="card-head">'
            '<span class="card-title">1. The Real-World Problem: Customer Churn</span>'
            '<span class="card-meta">Why businesses struggle to retain customers</span>'
            '</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            "Every subscription or service business loses customers over time — this is called "
            "**customer churn**. The hard part is not noticing after a customer cancels; it is "
            "**knowing who is at risk *before* they leave**.\n\n"
            "Without a systematic way to spot warning signs, companies only react once a "
            "cancellation request arrives, when it is usually too late.\n\n"
            "**Real-world examples across industries:**\n"
            "- **Telecommunications** *(this prototype's dataset)* — Month-to-month mobile or "
            "fiber-internet subscribers quietly switch to a competitor offering lower monthly fees "
            "or better technical support.\n"
            "- **Banking & Fintech** — Account holders stop moving their salary deposits or close "
            "accounts after recurring fees, slow support, or better digital features elsewhere.\n"
            "- **Streaming & SaaS Subscriptions** — Paying users cancel right after an "
            "introductory offer expires or when they stop using key add-on features."
        )
        st.info(
            "**Scope note:** Although churn affects many industries, this prototype is trained "
            "specifically on a **fictional telecommunications dataset** (7,043 records, 26.54% "
            "churn). It must be retrained and validated on a business's own data before real-world use."
        )

    with st.container(border=True, key="card_guide_2"):
        st.markdown(
            '<div class="card-head">'
            '<span class="card-title">2. How This System Solves the Problem</span>'
            '<span class="card-meta">From historical data to targeted action</span>'
            '</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            "Instead of guessing or reacting too late, this system uses a trained **Logistic "
            "Regression** pipeline to turn customer records into actionable risk estimates in three steps:"
        )
        st.markdown(
            """
            <div class="step-grid">
                <div class="step-box">
                    <div class="step-num">Step 1 · Predict Risk</div>
                    <div class="step-title">Estimate Churn Probability</div>
                    <p class="step-desc">
                        Analyzes 19 demographic, account, service, and billing attributes to
                        estimate each customer's probability of churning (0%–100%).
                    </p>
                </div>
                <div class="step-box">
                    <div class="step-num">Step 2 · Prioritize Effort</div>
                    <div class="step-title">Tune the Threshold</div>
                    <p class="step-desc">
                        Flags higher-risk accounts using a configurable Decision Threshold
                        (default 0.50) aligned with retention budget and staffing capacity.
                    </p>
                </div>
                <div class="step-box">
                    <div class="step-num">Step 3 · Act Early</div>
                    <div class="step-title">Intervene Before Exit</div>
                    <p class="step-desc">
                        Gives support and retention teams a focused list to contact before
                        cancellation with technical help, better plans, or loyalty incentives.
                    </p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.container(border=True, key="card_guide_3"):
        st.markdown(
            '<div class="card-head">'
            '<span class="card-title">3. How It Helps Businesses Improve Profit</span>'
            '<span class="card-meta">Illustrative scenario — not dataset revenue</span>'
            '</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            "Replacing customers is expensive, while offering discounts to *everyone* wastes "
            "margin on loyal customers who were never going to leave. **Targeted retention** "
            "protects profit on both sides: **save at-risk revenue** and **avoid wasted spend**.\n\n"
            "Assume **1,000** customers, **26.5%** expected churn (**265** churners, **735** loyal), "
            "**\\$300** average 6-month revenue per customer (\\$50/month), a **\\$40** retention "
            "offer per contacted customer, and a **30%** save rate among contacted churners:"
        )
        st.markdown(
            """
| Strategy | Customers Contacted | Offer Cost | Churners Saved | Revenue Preserved | Net Gain vs. Doing Nothing |
|---|---:|---:|---:|---:|---:|
| **Do nothing** | 0 | \\$0 | 0 | \\$0 | **\\$0** *(-\\$79,500 lost)* |
| **Offer everyone** | 1,000 | \\$40,000 | ~80 | \\$24,000 | **-\\$16,000** *(loses money)* |
| **Targeted (this model)** | **~225** | **\\$9,000** | ~44 | \\$13,200 | **+\\$4,200** *(77.5% lower budget)* |
            """
        )
        st.caption(
            "Computed using this model's real test-set **55.9% Recall** and **65.7% Precision** "
            "at the default `0.50` threshold (`265 × 0.5588 ≈ 148` actual churners flagged, "
            "`148 ÷ 0.6572 ≈ 225` total contacted, `148 × 30% ≈ 44` saved)."
        )

    c_left, c_right = st.columns(2, gap="medium")
    with c_left:
        with st.container(border=True, key="card_guide_4"):
            st.markdown(
                '<div class="card-head">'
                '<span class="card-title">4. Intended Users & Responsible Use</span>'
                '<span class="card-meta">Decision support</span>'
                '</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                "**Intended users:**\n"
                "- Business owners and managers\n"
                "- Customer retention and customer service teams\n"
                "- Marketing teams\n"
                "- Business and data analysts\n\n"
                "**Responsible use principles:**\n"
                "- Predictions are **probability estimates**, not guarantees of future behavior.\n"
                "- Final outreach decisions should always involve **human judgment** and aim "
                "to *help* customers (better support, fairer plans) rather than penalize them.\n"
                "- Subgroup fairness (`gender` and `SeniorCitizen`) was audited in Phase 6 "
                "(`reports/results/fairness_subgroup_evaluation.csv`)."
            )
    with c_right:
        with st.container(border=True, key="card_guide_5"):
            st.markdown(
                '<div class="card-head">'
                '<span class="card-title">5. Model Comparison Snapshot</span>'
                '<span class="card-meta">Test set (n = 1,409)</span>'
                '</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                """
| Model | Acc. | Prec. | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression** | **80.55%** | 65.72% | **55.88%** | **60.40%** | **84.21%** |
| Decision Tree | 72.11% | 47.55% | 49.20% | 48.36% | 64.77% |
| Random Forest | 78.64% | 62.54% | 48.66% | 54.74% | 81.85% |
| SVM (Calibrated) | 79.06% | **65.74%** | 44.12% | 52.80% | 79.75% |
                """
            )
            st.caption(
                "Logistic Regression was selected for the best overall F1-score, Recall, "
                "ROC-AUC, and CV-to-test consistency."
            )

    st.caption(
        "Project by **Hawassa University — ECE** · Source code and Kaggle dataset are "
        "linked in the header and sidebar."
    )


def main() -> None:
    st.set_page_config(
        page_title="Customer Churn Prediction System",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    _init_session_state()
    st.markdown(_build_theme_css(st.session_state["dark_mode"]), unsafe_allow_html=True)

    # Load trained pipeline safely
    try:
        model = load_cached_model()
        valid_categories = get_valid_categories(model)
    except (FileNotFoundError, RuntimeError) as exc:
        st.error(f"Could not load the trained model: {exc}")
        st.info(
            "Run `notebooks/04_model_development.ipynb` to generate "
            "`models/logistic_regression_pipeline.joblib`, then reload this page."
        )
        st.stop()

    # Sidebar: presets, KPIs, configurable threshold, links
    with st.sidebar:
        st.markdown("### 🎛️ Control Panel")
        st.caption("Populate customer profiles for rapid what-if testing or live demos.")

        if st.button("Load High-Risk Example", width="stretch"):
            _apply_profile(SAMPLE_PROFILES["High-Risk Example"])
        if st.button("Load Low-Risk Example", width="stretch"):
            _apply_profile(SAMPLE_PROFILES["Low-Risk Example"])
        if st.button("Reset to Defaults", type="tertiary", width="stretch"):
            _apply_profile(DEFAULT_FORM_VALUES)

        st.divider()
        st.markdown("**Selected Model**")
        st.caption("Logistic Regression Pipeline · 5-fold CV")
        st.markdown(
            """
            <div class="kpi-grid">
                <div class="kpi-box">
                    <div class="kpi-label">ROC-AUC</div>
                    <div class="kpi-value">0.8421</div>
                </div>
                <div class="kpi-box">
                    <div class="kpi-label">F1-Score</div>
                    <div class="kpi-value">0.6040</div>
                </div>
                <div class="kpi-box">
                    <div class="kpi-label">Accuracy</div>
                    <div class="kpi-value">80.6%</div>
                </div>
                <div class="kpi-box">
                    <div class="kpi-label">Recall</div>
                    <div class="kpi-value">55.9%</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()
        with st.expander("Advanced Settings"):
            active_th_preview = float(st.session_state.get("threshold_slider", DEFAULT_THRESHOLD))
            st.markdown(
                f'<div class="tenure-row" style="margin-bottom: 0.1rem;">'
                f'<span class="tenure-label">Decision Threshold</span>'
                f'<span class="tenure-pill">{active_th_preview:.2f}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
            threshold = st.slider(
                "Decision Threshold",
                min_value=0.10,
                max_value=0.90,
                value=DEFAULT_THRESHOLD,
                step=0.01,
                key="threshold_slider",
                label_visibility="collapsed",
                help=(
                    "Predicts 'Churn' when estimated churn probability is "
                    "greater than or equal to this threshold."
                ),
            )
            st.caption(
                f"Default `{DEFAULT_THRESHOLD:.2f}` matches Phase 6 evaluation. "
                "Lowering catches more churners (higher recall) with more false positives."
            )

        st.divider()
        st.caption(
            "**Prototype Info**\n\n"
            "Hawassa University · ECE\n\n"
            "IBM/Kaggle Telco Customer Churn (7,043 records)."
        )
        st.markdown(
            f'<a class="sidebar-link" href="{GITHUB_REPO_URL}" '
            f'target="_blank" rel="noopener noreferrer">'
            f'{GITHUB_ICON_SVG}<span>Awel-dev/customer-churn-prediction</span></a><br>'
            f'<a class="sidebar-link" href="{DATASET_URL}" '
            f'target="_blank" rel="noopener noreferrer">'
            f'{DATASET_ICON_SVG}<span>Kaggle Telco Churn Dataset</span></a>',
            unsafe_allow_html=True,
        )

    # Compact theme toggle cleanly above the header card (never overlaps on mobile)
    theme_icon = "☀️" if st.session_state["dark_mode"] else "🌙"
    if st.button(
        theme_icon,
        key="theme_toggle",
        help="Toggle light / dark theme",
    ):
        st.session_state["dark_mode"] = not st.session_state["dark_mode"]
        st.rerun()

    # Header Card: Title + Dataset + Source Code (clean 2-column layout)
    with st.container(border=True, key="card_header"):
        h_title, h_links = st.columns(
            [3.6, 1.5], gap="small", vertical_alignment="center"
        )
        with h_title:
            st.markdown(
                """
                <div style="padding: 0.18rem 0 0.18rem 0.2rem;">
                    <div class="top-title">Customer Churn Prediction System</div>
                    <p class="top-subtitle">
                        Adjust profile attributes to estimate churn probability and inspect top risk drivers in real time.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with h_links:
            st.markdown(
                f"""
                <div class="header-links">
                    <a class="pill-link" href="{DATASET_URL}" target="_blank" rel="noopener noreferrer">
                        {DATASET_ICON_SVG}<span>Dataset</span>
                    </a>
                    <a class="pill-link" href="{GITHUB_REPO_URL}" target="_blank" rel="noopener noreferrer">
                        {GITHUB_ICON_SVG}<span>Source Code</span>
                    </a>
                </div>
                """,
                unsafe_allow_html=True,
            )

    tab_predict, tab_about = st.tabs(["🔮 Churn Predictor", "📘 Problem & Business Value"])

    with tab_predict:
        left_col, right_col = st.columns([1.72, 1.0], gap="large")

        with left_col:
            # Card 1: Demographics
            with st.container(border=True, key="card_demo"):
                st.markdown(
                    '<div class="card-head">'
                    '<span class="card-title">Demographic Information</span>'
                    '<span class="card-meta">Household &amp; profile attributes</span>'
                    '</div>',
                    unsafe_allow_html=True,
                )
                d1, d2, d3, d4 = st.columns(4)
                with d1:
                    gender = st.segmented_control(
                        "Gender",
                        valid_categories["gender"],
                        selection_mode="single",
                        required=True,
                        width="stretch",
                        key="gender",
                    )
                with d2:
                    senior_label = st.segmented_control(
                        "Senior Citizen",
                        ["No", "Yes"],
                        selection_mode="single",
                        required=True,
                        width="stretch",
                        key="SeniorCitizen",
                    )
                with d3:
                    partner = st.segmented_control(
                        "Partner",
                        valid_categories["Partner"],
                        selection_mode="single",
                        required=True,
                        width="stretch",
                        key="Partner",
                    )
                with d4:
                    dependents = st.segmented_control(
                        "Dependents",
                        valid_categories["Dependents"],
                        selection_mode="single",
                        required=True,
                        width="stretch",
                        key="Dependents",
                    )

            # Card 2: Account Information
            with st.container(border=True, key="card_account"):
                st.markdown(
                    '<div class="card-head">'
                    '<span class="card-title">Account Information</span>'
                    '<span class="card-meta">Contract terms, tenure &amp; billing</span>'
                    '</div>',
                    unsafe_allow_html=True,
                )
                a1, a2 = st.columns(2, gap="medium")
                with a1:
                    current_tenure = int(st.session_state["tenure_value"])
                    st.markdown(
                        f'<div class="tenure-row">'
                        f'<span class="tenure-label">Tenure (months)</span>'
                        f'<span class="tenure-pill">{current_tenure} mo</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    if st.session_state.get("manual_tenure", False):
                        st.session_state["tenure_manual"] = current_tenure
                        tenure = int(
                            st.number_input(
                                "Tenure (months)",
                                min_value=0,
                                max_value=240,
                                step=1,
                                label_visibility="collapsed",
                                key="tenure_manual",
                                on_change=_sync_tenure_from_manual,
                            )
                        )
                    else:
                        clamped = min(current_tenure, 72)
                        st.session_state["tenure_value"] = clamped
                        st.session_state["tenure"] = clamped
                        st.session_state["tenure_slider"] = clamped
                        tenure = int(
                            st.slider(
                                "Tenure (months)",
                                min_value=0,
                                max_value=72,
                                step=1,
                                label_visibility="collapsed",
                                key="tenure_slider",
                                on_change=_sync_tenure_from_slider,
                            )
                        )
                    st.checkbox("Enter months manually", key="manual_tenure")
                    paperless = st.segmented_control(
                        "Paperless Billing",
                        ["Yes", "No"],
                        selection_mode="single",
                        required=True,
                        width="stretch",
                        key="PaperlessBilling",
                    )
                with a2:
                    contract = st.segmented_control(
                        "Contract Type",
                        valid_categories["Contract"],
                        format_func=lambda c: CONTRACT_DISPLAY.get(c, c),
                        selection_mode="single",
                        required=True,
                        width="stretch",
                        key="Contract",
                    )
                    payment_method = st.selectbox(
                        "Payment Method",
                        valid_categories["PaymentMethod"],
                        key="PaymentMethod",
                    )

            # Card 3: Service Subscriptions (exact 2+3 visual layout matching mockup;
            # remaining 4 service inputs kept cleanly inside a collapsible expander)
            with st.container(border=True, key="card_services"):
                st.markdown(
                    '<div class="card-head">'
                    '<span class="card-title">Service Subscriptions</span>'
                    '<span class="card-meta">Add-ons auto-lock when base service is off</span>'
                    '</div>',
                    unsafe_allow_html=True,
                )
                s1, s2 = st.columns([1.0, 2.0], gap="medium")
                with s1:
                    phone_service = st.segmented_control(
                        "Phone Service",
                        ["Yes", "No"],
                        selection_mode="single",
                        required=True,
                        width="stretch",
                        key="PhoneService",
                    )
                with s2:
                    internet_service = st.segmented_control(
                        "Internet Service",
                        ["Fiber optic", "DSL", "No"],
                        format_func=lambda v: INTERNET_DISPLAY.get(v, v),
                        selection_mode="single",
                        required=True,
                        width="stretch",
                        key="InternetService",
                    )

                def _render_addon(feature_key: str):
                    if internet_service == "No":
                        st.session_state[feature_key] = "No internet service"
                        return st.segmented_control(
                            ADDON_LABELS[feature_key],
                            ["No internet service"],
                            format_func=lambda _: "No internet",
                            selection_mode="single",
                            required=True,
                            disabled=True,
                            width="stretch",
                            key=feature_key,
                        )
                    addon_options = ["No", "Yes"]
                    _sanitize_option(feature_key, addon_options)
                    return st.segmented_control(
                        ADDON_LABELS[feature_key],
                        addon_options,
                        selection_mode="single",
                        required=True,
                        width="stretch",
                        key=feature_key,
                    )

                addon_values = {}
                if internet_service == "No":
                    st.caption("No internet service selected — internet add-ons are automatically locked.")

                primary_addons = ("OnlineSecurity", "TechSupport", "StreamingTV")
                p_cols = st.columns(3, gap="medium")
                for col, feature in zip(p_cols, primary_addons):
                    with col:
                        addon_values[feature] = _render_addon(feature)

                with st.expander(
                    "More service options (Multiple Lines, Online Backup, Device Protection, Streaming Movies)"
                ):
                    e1, e2 = st.columns(2, gap="medium")
                    with e1:
                        if phone_service == "No":
                            st.session_state["MultipleLines"] = "No phone service"
                            multiple_lines = st.segmented_control(
                                "Multiple Lines",
                                ["No phone service"],
                                format_func=lambda _: "No phone",
                                selection_mode="single",
                                required=True,
                                disabled=True,
                                width="stretch",
                                key="MultipleLines",
                            )
                        else:
                            ml_options = ["No", "Yes"]
                            _sanitize_option("MultipleLines", ml_options)
                            multiple_lines = st.segmented_control(
                                "Multiple Lines",
                                ml_options,
                                selection_mode="single",
                                required=True,
                                width="stretch",
                                key="MultipleLines",
                            )
                        addon_values["DeviceProtection"] = _render_addon("DeviceProtection")
                    with e2:
                        addon_values["OnlineBackup"] = _render_addon("OnlineBackup")
                        addon_values["StreamingMovies"] = _render_addon("StreamingMovies")

            # Card 4: Financial Information (aligned inputs + clean full-width checkbox)
            with st.container(border=True, key="card_financial"):
                st.markdown(
                    '<div class="card-head">'
                    '<span class="card-title">Financial Information</span>'
                    '<span class="card-meta">Monthly &amp; cumulative account charges</span>'
                    '</div>',
                    unsafe_allow_html=True,
                )
                f1, f2 = st.columns(2, gap="medium")
                with f1:
                    monthly_charges = st.number_input(
                        "Monthly Charges ($)",
                        min_value=0.0,
                        max_value=500.0,
                        step=1.0,
                        format="%.2f",
                        key="MonthlyCharges",
                    )
                with f2:
                    if st.session_state.get("auto_total_charges", False):
                        st.session_state["TotalCharges"] = round(
                            float(tenure) * float(monthly_charges), 2
                        )
                        total_charges = st.number_input(
                            "Total Charges ($)",
                            min_value=0.0,
                            max_value=50000.0,
                            step=10.0,
                            format="%.2f",
                            key="TotalCharges",
                            disabled=True,
                        )
                    else:
                        total_charges = st.number_input(
                            "Total Charges ($)",
                            min_value=0.0,
                            max_value=50000.0,
                            step=10.0,
                            format="%.2f",
                            key="TotalCharges",
                        )
                auto_calc = st.checkbox(
                    "Auto-calculate Total Charges (tenure × Monthly Charges)",
                    key="auto_total_charges",
                )

        customer_input = {
            "gender": gender,
            "SeniorCitizen": 1 if senior_label == "Yes" else 0,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": int(tenure),
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment_method,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            **addon_values,
            "MonthlyCharges": float(monthly_charges),
            "TotalCharges": float(total_charges),
        }

        # Live prediction & risk drivers panel (updates instantly on every input change)
        with right_col:
            with st.container(border=True, key="card_result"):
                try:
                    result = predict_churn(customer_input, model=model, threshold=threshold)
                    drivers = get_top_risk_drivers(customer_input, model=model, top_n=5)
                except ValueError as exc:
                    st.error(f"Invalid input: {exc}")
                    st.stop()

                churn_prob = result["churn_probability"]
                stay_prob = result["no_churn_probability"]
                active_threshold = result["threshold"]
                is_churn = result["prediction"] == 1

                pill_cls = "risk-high" if is_churn else "risk-low"
                pill_txt = "HIGH RISK" if is_churn else "LOW RISK"
                st.markdown(
                    f'<div class="result-head">'
                    f'<span class="card-title">Prediction Result</span>'
                    f'<span class="risk-pill {pill_cls}">{pill_txt}</span>'
                    f'</div>'
                    f'<div class="card-meta">Logistic Regression · Live score</div>',
                    unsafe_allow_html=True,
                )

                if is_churn:
                    st.markdown(
                        f'<div class="result-banner banner-high">'
                        f'<div class="banner-title">Prediction: Churn (Likely to Leave)</div>'
                        f'<p class="banner-sub">Probability meets or exceeds the active churn threshold ({active_threshold:.2f}).</p>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f'<div class="result-banner banner-low">'
                        f'<div class="banner-title">Prediction: Retain (Likely to Stay)</div>'
                        f'<p class="banner-sub">Probability is below the active churn threshold ({active_threshold:.2f}).</p>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                _render_threshold_gauge(churn_prob, active_threshold, is_churn)

                st.markdown(
                    f"""
                    <div class="prob-grid">
                        <div class="prob-tile">
                            <div class="prob-label">Churn Risk</div>
                            <div class="prob-value">{churn_prob * 100:.1f}%</div>
                        </div>
                        <div class="prob-tile">
                            <div class="prob-label">Retention</div>
                            <div class="prob-value">{stay_prob * 100:.1f}%</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown(
                    '<div class="card-head" style="margin-bottom: 0.35rem;">'
                    '<span class="card-title" style="font-size: 0.94rem;">Top Risk Drivers</span>'
                    '<span class="card-meta">Feature impact</span>'
                    '</div>',
                    unsafe_allow_html=True,
                )
                driver_html = "".join(
                    f'<div class="driver-row">'
                    f'<span class="driver-name">{escape(d["label"])}</span>'
                    f'<span class="{"driver-pos" if d["prob_impact_pp"] >= 0 else "driver-neg"}">'
                    f'{d["prob_impact_pp"]:+.1f}%</span>'
                    f'</div>'
                    for d in drivers
                )
                st.markdown(driver_html, unsafe_allow_html=True)
                st.caption(
                    "Estimated single-feature shift in churn probability from the trained "
                    "Logistic Regression weights (+ raises risk, − lowers risk)."
                )

                for msg in result["warnings"]:
                    st.warning(msg)

            st.caption(
                "**Disclaimer:** Academic prototype trained on a fictional telecom dataset. "
                "Predictions are probability estimates for decision support, not guaranteed outcomes."
            )

    with tab_about:
        _render_business_guide()


if __name__ == "__main__":
    main()
