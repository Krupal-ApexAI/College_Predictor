"""
Streamlit Web Application: TG EAPCET / TS EAMCET College Predictor Dashboard.
Author: Senior AI Architect
Description:
    A premium, Microsoft-level interactive web app that allows students to input
    their rank, caste, and gender to predict admission outcomes. Features
    glassmorphism UI, Plotly interactive charts, Monte Carlo probability modeling,
    and comprehensive historical trend analysis.

    v2.0 — Complete UI/UX redesign with dark theme, glassmorphism cards,
    Plotly charts, and professional data presentation.
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
import plotly.graph_objects as go
import plotly.express as px

# Add scripts directory to path to import PredictorEngine
sys.path.append(os.path.join(os.path.dirname(__file__), "scripts"))
from predictor_engine import PredictorEngine

# ── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="EAPCET College Predictor 2026",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Theme Selection ───────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-section" style="margin-top: 0; padding-bottom: 0.2rem; border-bottom: none;">🎨 UI Theme</div>', unsafe_allow_html=True)
    is_dark = st.toggle("🌙 Dark Mode", value=True, help="Toggle between Light and Dark mode.")

# Define all theme color variables
if is_dark:
    theme_css = """
    :root {
        --text-color: #e2e8f0;
        --background-color: #0b0f19;
        --card-bg: rgba(255, 255, 255, 0.03);
        --card-border: rgba(255, 255, 255, 0.08);
        --accent-purple: #c4b5fd;
        --accent-pink: #f472b6;
        --info-bg: rgba(99, 102, 241, 0.06);
        --info-border: rgba(99, 102, 241, 0.15);
        --info-text: #a5b4fc;
        --chip-bg: rgba(99, 102, 241, 0.08);
        --chip-text: #a5b4fc;
        --color-safe: #10b981;
        --color-moderate: #f59e0b;
        --color-ambitious: #ef4444;
        --background-gradient: linear-gradient(180deg, #0b0f19 0%, #0c101d 100%);
        --sidebar-background: linear-gradient(180deg, #0b0f19 0%, #0f1629 100%);
        --text-primary: #e2e8f0;
        --text-secondary: #94a3b8;
        --header-border: rgba(255, 255, 255, 0.06);
        --chip-bg-hover: rgba(99, 102, 241, 0.15);
    }
    """
else:
    theme_css = """
    :root {
        --text-color: #0f172a;
        --background-color: #f8fafc;
        --card-bg: #ffffff;
        --card-border: #e2e8f0;
        --accent-purple: #4f46e5;
        --accent-pink: #db2777;
        --info-bg: rgba(79, 70, 229, 0.05);
        --info-border: rgba(79, 70, 229, 0.15);
        --info-text: #4f46e5;
        --chip-bg: rgba(79, 70, 229, 0.08);
        --chip-text: #4f46e5;
        --color-safe: #059669;
        --color-moderate: #d97706;
        --color-ambitious: #dc2626;
        --background-gradient: linear-gradient(180deg, #f8fafc 0%, #f1f5f9 100%);
        --sidebar-background: linear-gradient(180deg, #ffffff 0%, #f1f5f9 100%);
        --text-primary: #0f172a;
        --text-secondary: #475569;
        --header-border: #cbd5e1;
        --chip-bg-hover: rgba(79, 70, 229, 0.15);
    }
    """

# ── Dynamic Stylesheet Injection ──────────────────────────────────────────────
st.markdown(f"""
<style>
    {theme_css}

    /* ── Google Fonts ── */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Plus+Jakarta+Sans:wght@300;400;500;600;700&family=Inter:wght@300;400;500;600;700&display=swap');

    /* ── Global Reset & Typography ── */
    html, body, [class*="css"], .stMarkdown, p, li, label, span, div, h1, h2, h3, h4, h5, h6 {{
        font-family: 'Inter', 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        -webkit-font-smoothing: antialiased;
    }}

    h1, h2, h3, h4, h5, h6 {{
        font-family: 'Outfit', sans-serif !important;
        font-weight: 700 !important;
        letter-spacing: -0.3px;
        color: var(--text-color) !important;
    }}

    p, li, label, span, div {{
        color: var(--text-color);
    }}

    /* ── Main Container ── */
    .main .block-container {{
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1280px;
    }}

    /* ── Custom Scrollbar ── */
    ::-webkit-scrollbar {{ width: 6px; height: 6px; }}
    ::-webkit-scrollbar-track {{ background: rgba(255,255,255,0.02); }}
    ::-webkit-scrollbar-thumb {{ background: rgba(99,102,241,0.3); border-radius: 3px; }}
    ::-webkit-scrollbar-thumb:hover {{ background: rgba(99,102,241,0.5); }}

    /* Force App backgrounds */
    .stApp, [data-testid="stAppViewContainer"], .main, [data-testid="stHeader"], html, body {{
        background: var(--background-gradient) !important;
        background-color: var(--background-color) !important;
        background-image: none !important;
        color: var(--text-color) !important;
    }}

    /* Force Sidebar background */
    section[data-testid="stSidebar"] {{
        background: var(--sidebar-background) !important;
        background-color: var(--background-color) !important;
        border-right: 1px solid var(--card-border) !important;
    }}

    section[data-testid="stSidebar"] label {{
        color: var(--text-secondary) !important;
        font-weight: 700 !important;
        font-size: 0.82rem !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }}

    /* ── Glassmorphism Card ── */
    .glass-card {{
        background: color-mix(in srgb, var(--text-color) 3%, var(--background-color)) !important;
        border: 1px solid color-mix(in srgb, var(--text-color) 8%, transparent) !important;
        border-radius: 16px;
        padding: 1.5rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.05);
        transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
    }}

    .glass-card:hover {{
        transform: translateY(-2px);
        border-color: rgba(99,102,241,0.3) !important;
        box-shadow: 0 8px 30px rgba(99, 102, 241, 0.08);
    }}

    /* ── Metric Cards ── */
    .metric-card {{
        background: color-mix(in srgb, var(--text-color) 3%, var(--background-color)) !important;
        border: 1px solid color-mix(in srgb, var(--text-color) 8%, transparent) !important;
        border-radius: 16px;
        padding: 1.3rem 1rem;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.05);
        transition: transform 0.25s ease, border-color 0.25s ease;
    }}

    .metric-card:hover {{
        transform: translateY(-3px);
        border-color: rgba(139,92,246,0.3) !important;
    }}

    .metric-val {{
        font-size: 1.9rem;
        font-weight: 800;
        font-family: 'Outfit', sans-serif;
        color: var(--text-color) !important;
        line-height: 1.1;
    }}

    .metric-lbl {{
        font-size: 0.72rem;
        color: color-mix(in srgb, var(--text-color) 60%, transparent) !important;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        margin-top: 0.4rem;
        font-weight: 700;
    }}

    /* ── Status Pills ── */
    .pill-safe {{
        display: inline-block;
        padding: 3px 10px;
        border-radius: 10px;
        font-size: 0.78rem;
        font-weight: 700;
        background: rgba(16,185,129,0.12) !important;
        color: #10b981 !important;
        border: 1px solid rgba(16,185,129,0.2) !important;
    }}

    .pill-moderate {{
        display: inline-block;
        padding: 3px 10px;
        border-radius: 10px;
        font-size: 0.78rem;
        font-weight: 700;
        background: rgba(245,158,11,0.12) !important;
        color: #d97706 !important;
        border: 1px solid rgba(245,158,11,0.2) !important;
    }}

    .pill-ambitious {{
        display: inline-block;
        padding: 3px 10px;
        border-radius: 10px;
        font-size: 0.78rem;
        font-weight: 700;
        background: rgba(239,68,68,0.12) !important;
        color: #ef4444 !important;
        border: 1px solid rgba(239,68,68,0.2) !important;
    }}

    /* ── Section Headers ── */
    .section-header {{
        font-family: 'Outfit', sans-serif;
        font-size: 1.15rem;
        font-weight: 800;
        color: var(--text-color) !important;
        margin: 1.5rem 0 0.8rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid color-mix(in srgb, var(--text-color) 10%, transparent) !important;
    }}

    /* ── Sidebar Section Headers ── */
    .sidebar-section {{
        font-family: 'Outfit', sans-serif;
        font-size: 0.9rem;
        font-weight: 700;
        color: #ec4899 !important;
        margin: 1.6rem 0 0.8rem 0;
        padding-bottom: 0.4rem;
        border-bottom: 1px solid rgba(236, 72, 153, 0.15);
        letter-spacing: 0.3px;
    }}

    /* ── Info Box ── */
    .info-box {{
        background: rgba(99,102,241,0.06) !important;
        border: 1px solid rgba(99,102,241,0.15) !important;
        border-radius: 14px;
        padding: 1rem 1.2rem;
        color: #6366f1 !important;
        font-size: 0.88rem;
        line-height: 1.6;
        margin: 1rem 0;
    }}

    .info-box strong {{
        color: var(--text-color) !important;
        font-weight: 700;
    }}

    /* ── Tabs ── */
    .stApp [data-baseweb="tab-list"] {{
        gap: 4px;
        background: color-mix(in srgb, var(--text-color) 3%, var(--background-color)) !important;
        border-radius: 12px;
        padding: 4px;
        border: 1px solid color-mix(in srgb, var(--text-color) 8%, transparent) !important;
    }}

    .stApp [data-baseweb="tab"] {{
        border-radius: 10px;
        padding: 8px 20px;
        font-weight: 700;
        font-size: 0.88rem;
        font-family: 'Inter', sans-serif;
        color: color-mix(in srgb, var(--text-color) 60%, transparent) !important;
    }}

    .stApp [aria-selected="true"] {{
        background: rgba(99,102,241,0.08) !important;
        border-color: rgba(99,102,241,0.15) !important;
        color: #6366f1 !important;
    }}

    /* ── Alert Overrides ── */
    .stAlert {{
        border-radius: 14px !important;
    }}

    /* ── Footer ── */
    .footer-container {{
        margin-top: 3rem;
        padding: 1.5rem 0;
        border-top: 1px solid color-mix(in srgb, var(--text-color) 8%, transparent);
        text-align: center;
    }}

    .footer-text {{
        font-size: 0.78rem;
        color: color-mix(in srgb, var(--text-color) 60%, transparent);
        line-height: 1.6;
    }}

    .footer-text a {{
        color: #6366f1;
        text-decoration: none;
    }}

    /* ── College Detail Card ── */
    .detail-card {{
        background: color-mix(in srgb, var(--text-color) 3%, var(--background-color)) !important;
        border: 1px solid color-mix(in srgb, var(--text-color) 8%, transparent) !important;
        border-radius: 16px;
        padding: 1.5rem;
    }}

    .detail-label {{
        font-size: 0.78rem;
        color: color-mix(in srgb, var(--text-color) 60%, transparent) !important;
        text-transform: uppercase;
        letter-spacing: 1px;
        font-weight: 800;
        margin-bottom: 0.25rem;
    }}

    .detail-value {{
        font-size: 1.05rem;
        color: var(--text-color) !important;
        font-weight: 700;
        margin-bottom: 1.0rem;
    }}

    /* ── Branch Chip ── */
    .branch-chip {{
        display: inline-block;
        background: rgba(99,102,241,0.08) !important;
        border: 1px solid rgba(99,102,241,0.15) !important;
        border-radius: 8px;
        padding: 4px 12px;
        margin: 3px 4px;
        font-size: 0.82rem;
        color: #6366f1 !important;
        font-weight: 600;
        transition: background 0.2s ease, border-color 0.2s ease;
    }}

    /* ── Download Button ── */
    .stDownloadButton > button {{
        background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        padding: 0.5rem 1.5rem !important;
        transition: opacity 0.2s ease, transform 0.2s ease !important;
    }}

    .stDownloadButton > button:hover {{
        opacity: 0.9 !important;
        transform: translateY(-1px) !important;
    }}

    /* Input overrides for light/dark modes */
    div[data-baseweb="select"] > div, div[data-baseweb="select"] *, input {{
        color: var(--text-color) !important;
        background-color: var(--card-bg) !important;
    }}

    div[role="listbox"] ul li {{
        color: var(--text-color) !important;
        background-color: var(--background-color) !important;
    }}

    .stMarkdown, p, li, label, .stSelectbox label, .stNumberInput label {{
        color: var(--text-color) !important;
    }}
</style>
""", unsafe_allow_html=True)


# ── Plotly Theme Helper ───────────────────────────────────────────────────────
def apply_plotly_theme(fig, is_dark, height=400):
    """Apply consistent theme to all Plotly figures based on dark/light mode selection."""
    template = 'plotly_dark' if is_dark else 'plotly_white'
    text_color = '#94a3b8' if is_dark else '#475569'
    grid_color = 'rgba(255,255,255,0.06)' if is_dark else 'rgba(0,0,0,0.06)'
    zeroline_color = 'rgba(255,255,255,0.1)' if is_dark else 'rgba(0,0,0,0.1)'

    fig.update_layout(
        template=template,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family='Inter, Plus Jakarta Sans, sans-serif', color=text_color, size=12),
        margin=dict(l=20, r=20, t=40, b=20),
        height=height,
        xaxis=dict(gridcolor=grid_color, zerolinecolor=zeroline_color),
        yaxis=dict(gridcolor=grid_color, zerolinecolor=zeroline_color),
        legend=dict(bgcolor='rgba(0,0,0,0)', bordercolor=grid_color),
    )
    return fig


# ── Load Predictor Engine ─────────────────────────────────────────────────────
CSV_PATH = os.path.join(os.path.dirname(__file__), "data", "processed", "eapcet_cutoffs_master.csv")

@st.cache_resource
def get_predictor():
    return PredictorEngine(CSV_PATH)

try:
    predictor = get_predictor()
except Exception as e:
    st.error(f"⚠️ Failed to initialize predictor engine. Ensure the data pipeline has been executed.\n\nError: {e}")
    st.stop()


# ── Hero Header ───────────────────────────────────────────────────────────────
total_records = len(predictor.df)
num_colleges = predictor.df['college_code'].nunique()
num_branches = predictor.df['branch_code'].nunique()
year_range = f"{predictor.df['year'].min()}–{predictor.df['year'].max()}"
num_years = predictor.df['year'].nunique()

st.markdown(f"""
<div style="padding: 1rem 0 2rem 0; border-bottom: 1px solid var(--header-border); margin-bottom: 2rem;">
    <div style="display: inline-flex; align-items: center; background: var(--chip-bg); border: 1px solid var(--info-border); border-radius: 20px; padding: 4px 12px; font-size: 0.78rem; font-weight: 700; color: var(--chip-text); letter-spacing: 0.5px;">
        ✦ TG EAPCET ADMISSIONS ENGINE 2026
    </div>
    <h1 style="font-size: 2.8rem; font-weight: 800; color: var(--text-primary); letter-spacing: -1.2px; margin: 0.6rem 0 0.4rem 0; line-height: 1.1;">
        College Predictor
    </h1>
    <p style="font-size: 1.05rem; color: var(--text-secondary); margin: 0 0 1rem 0; max-width: 800px; line-height: 1.5;">
        AI-powered counseling analysis using Monte Carlo probability models trained on <strong>{total_records:,}+ records</strong> across <strong>{num_colleges} colleges</strong>.
    </p>
</div>
""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-section">Your EAPCET Rank</div>', unsafe_allow_html=True)
    student_rank = st.number_input(
        "Enter your TG EAPCET Rank",
        min_value=1,
        max_value=250000,
        value=15000,
        step=100,
        help="Enter your exact rank obtained in EAPCET MPC stream."
    )

    st.markdown('<div class="sidebar-section">Candidate Profile</div>', unsafe_allow_html=True)

    # Category
    cats = predictor.get_unique_categories()
    common_cats = ['OC', 'BC_B', 'BC_D', 'BC_A', 'BC_E', 'EWS', 'SC', 'ST']
    sorted_cats = [c for c in common_cats if c in cats] + [c for c in cats if c not in common_cats]

    category = st.selectbox(
        "Admission Category",
        options=sorted_cats,
        index=0,
        help="Select the reservation category you are claiming."
    )

    # Gender
    gender_label = st.selectbox(
        "Gender",
        options=["Male / General", "Female"],
        index=0,
        help="Females are eligible for both general and female-only seats."
    )
    gender = 'F' if gender_label == "Female" else 'M'

    st.markdown('<div class="sidebar-section">Advanced Filters</div>', unsafe_allow_html=True)

    with st.expander("College Type", expanded=False):
        types = sorted(predictor.df['college_type'].dropna().unique())
        selected_types = st.multiselect(
            "Filter by management",
            options=types,
            default=types,
            help="Government/University versus Private institutions.",
            label_visibility="collapsed"
        )

    with st.expander("District Selection (Hyderabad region pre-selected)", expanded=True):
        districts = predictor.get_unique_districts()
        default_districts = [d for d in ['HYD', 'RR', 'MDL'] if d in districts]
        selected_districts = st.multiselect(
            "Filter by district",
            options=districts,
            default=default_districts,
            help="Leave blank or clear selection to search all districts.",
            label_visibility="collapsed"
        )

    with st.expander("Branch Preference", expanded=False):
        branch_dict = predictor.get_unique_branches()
        branch_options = sorted(branch_dict.keys())
        selected_branches = st.multiselect(
            "Filter by branch",
            options=branch_options,
            format_func=lambda x: f"{x} — {branch_dict[x]}",
            default=[],
            help="Leave blank to search all branches.",
            label_visibility="collapsed"
        )


# ── Run Predictions ───────────────────────────────────────────────────────────
with st.spinner("🔮 Running 10,000 Monte Carlo simulations per option…"):
    pred_df = predictor.predict(
        student_rank=student_rank,
        category=category,
        gender=gender,
        selected_branches=selected_branches if selected_branches else None,
        selected_districts=selected_districts if selected_districts else None,
        selected_types=selected_types if selected_types else None
    )


# ── Main Tabs ─────────────────────────────────────────────────────────────────
tab_pred, tab_analytics, tab_directory = st.tabs([
    "Predictor",
    "Analytics",
    "Institutions"
])


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1: PREDICTIONS
# ═══════════════════════════════════════════════════════════════════════════════
with tab_pred:
    if pred_df.empty:
        st.warning("No matches found for your selected filters. Try broadening your branch, district, or college type filters.")
    else:
        # ── Metric Cards ──
        safe_count = len(pred_df[pred_df['status'] == 'Safe'])
        mod_count = len(pred_df[pred_df['status'] == 'Moderate'])
        amb_count = len(pred_df[pred_df['status'] == 'Ambitious'])

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f"""
            <div class="metric-card" style="border-top: 4px solid var(--accent-purple);">
                <div class="metric-val" style="color:var(--text-primary);">{student_rank:,}</div>
                <div class="metric-lbl">Your Rank</div>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="metric-card" style="border-top: 4px solid var(--color-safe);">
                <div class="metric-val" style="color:var(--color-safe);">{safe_count}</div>
                <div class="metric-lbl">Safe Options</div>
            </div>""", unsafe_allow_html=True)
        with c3:
            st.markdown(f"""
            <div class="metric-card" style="border-top: 4px solid var(--color-moderate);">
                <div class="metric-val" style="color:var(--color-moderate);">{mod_count}</div>
                <div class="metric-lbl">Moderate Options</div>
            </div>""", unsafe_allow_html=True)
        with c4:
            st.markdown(f"""
            <div class="metric-card" style="border-top: 4px solid var(--color-ambitious);">
                <div class="metric-val" style="color:var(--color-ambitious);">{amb_count}</div>
                <div class="metric-lbl">Ambitious Options</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Redundant info box removed

        # ── Search Filter ──
        search_query = st.text_input(
            "🔍 Search results",
            "",
            placeholder="Search by college code, name, branch…",
            label_visibility="collapsed"
        )
        st.markdown('<div style="margin-bottom: 0.5rem;"></div>', unsafe_allow_html=True)

        # ── Prepare Display DataFrame ──
        display_cols = [
            "preference_order", "college_code", "college_name", "district", "branch_code",
            "branch_name", "college_type", "latest_cutoff", "predicted_cutoff",
            "probability", "status"
        ]
        table_df = pred_df[display_cols].copy()
        # Format district with marker if it is in Hyderabad region
        table_df['district'] = table_df['district'].apply(
            lambda d: f"📍 {d} (Metro)" if d in ['HYD', 'RR', 'MDL'] else d
        )
        table_df['probability'] = table_df['probability'].apply(lambda x: f"{x:.1%}")

        if search_query:
            sq = search_query.strip()
            table_df = table_df[
                table_df['college_name'].str.contains(sq, case=False, na=False) |
                table_df['college_code'].str.contains(sq, case=False, na=False) |
                table_df['branch_name'].str.contains(sq, case=False, na=False) |
                table_df['branch_code'].str.contains(sq, case=False, na=False)
            ]

        # ── Interactive DataFrame ──
        st.markdown('<div class="section-header">Match Results — Sorted by Quality Preference</div>', unsafe_allow_html=True)

        st.dataframe(
            table_df,
            column_config={
                "preference_order": st.column_config.NumberColumn("Choice #", format="%d", width="small"),
                "college_code": st.column_config.TextColumn("Code", width="small"),
                "college_name": st.column_config.TextColumn("College Name", width="large"),
                "district": st.column_config.TextColumn("District", width="small"),
                "branch_code": st.column_config.TextColumn("Branch", width="small"),
                "branch_name": st.column_config.TextColumn("Branch Name", width="medium"),
                "college_type": st.column_config.TextColumn("Type", width="small"),
                "latest_cutoff": st.column_config.NumberColumn("2025 Cutoff", format="%d"),
                "predicted_cutoff": st.column_config.NumberColumn("Predicted 2026", format="%d"),
                "probability": st.column_config.TextColumn("Admission Prob", width="small"),
                "status": st.column_config.TextColumn("Status", width="small"),
            },
            hide_index=True,
            use_container_width=True,
            height=480
        )

        # ── CSV Download ──
        csv_export = pred_df[display_cols].copy()
        csv_export['probability'] = pred_df['probability'].apply(lambda x: f"{x:.1%}")
        csv_data = csv_export.to_csv(index=False).encode('utf-8')

        st.download_button(
            label="📥 Download Predictions as CSV",
            data=csv_data,
            file_name=f"eapcet_predictions_rank_{student_rank}_{category}_{gender}.csv",
            mime="text/csv"
        )

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Detail Panel ──
        st.markdown('<div class="section-header">College Detail & Historical Trends</div>', unsafe_allow_html=True)

        college_list = [
            f"{r['college_code']} — {r['college_name']} ({r['branch_code']})"
            for _, r in pred_df.iterrows()
        ]

        selected_option = st.selectbox(
            "Select a college-branch to inspect:",
            options=college_list,
            index=0
        )

        if selected_option:
            sel_code = selected_option.split(" — ")[0].strip()
            sel_branch = selected_option.split("(")[-1].split(")")[0].strip()

            detail_row = pred_df[
                (pred_df['college_code'] == sel_code) &
                (pred_df['branch_code'] == sel_branch)
            ].iloc[0]
            history = detail_row['history']

            det1, det2 = st.columns([2, 3])

            with det1:
                st.markdown(f"#### {detail_row['college_name']}")

                # Status pill
                status = detail_row['status']
                pill_class = f"pill-{status.lower()}"
                st.markdown(f'<span class="{pill_class}">{status}</span>', unsafe_allow_html=True)

                st.markdown(f"""
                <div class="detail-card" style="margin-top:1rem;">
                    <div class="detail-label">College Code</div>
                    <div class="detail-value">{detail_row['college_code']}</div>
                    <div class="detail-label">Branch</div>
                    <div class="detail-value">{detail_row['branch_name']} ({detail_row['branch_code']})</div>
                    <div class="detail-label">Location</div>
                    <div class="detail-value">{detail_row['place']}, {detail_row['district']}{' 🌟 (Hyderabad Metro)' if detail_row['district'] in ['HYD', 'RR', 'MDL'] else ''}</div>
                    <div class="detail-label">Affiliation</div>
                    <div class="detail-value">{detail_row['affiliation']}</div>
                    <div class="detail-label">Management Type</div>
                    <div class="detail-value">{detail_row['college_type']}</div>
                    <div class="detail-label">2025 Cutoff</div>
                    <div class="detail-value">{detail_row['latest_cutoff']:,}</div>
                    <div class="detail-label">Predicted 2026</div>
                    <div class="detail-value">{detail_row['predicted_cutoff']:,}</div>
                    <div class="detail-label">Admission Probability</div>
                    <div class="detail-value" style="color:#8b5cf6; font-weight:800; font-size:1.2rem;">{detail_row['probability']:.1%}</div>
                </div>
                """, unsafe_allow_html=True)

            with det2:
                hist_years = sorted(history.keys())
                hist_cutoffs = [history[y] for y in hist_years]

                # Build Plotly chart
                fig = go.Figure()

                # Cutoff trend line
                fig.add_trace(go.Scatter(
                    x=[str(y) for y in hist_years],
                    y=hist_cutoffs,
                    mode='lines+markers',
                    name='Cutoff Rank',
                    line=dict(color='#8b5cf6', width=3),
                    marker=dict(size=10, color='#8b5cf6', line=dict(width=2, color='#c4b5fd')),
                    fill='tozeroy',
                    fillcolor='rgba(139,92,246,0.08)',
                    hovertemplate='Year: %{x}<br>Cutoff: %{y:,}<extra></extra>'
                ))

                # Student rank reference line
                fig.add_trace(go.Scatter(
                    x=[str(y) for y in hist_years],
                    y=[student_rank] * len(hist_years),
                    mode='lines',
                    name=f'Your Rank ({student_rank:,})',
                    line=dict(color='#f472b6', width=2, dash='dash'),
                    hovertemplate='Your Rank: %{y:,}<extra></extra>'
                ))

                fig.update_layout(
                    title=dict(text='Cutoff Rank History', font=dict(size=16, color=('#e2e8f0' if is_dark else '#0f172a'))),
                    xaxis_title='Year',
                    yaxis_title='Closing Rank',
                    legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
                    hovermode='x unified'
                )
                apply_plotly_theme(fig, is_dark, height=420)

                st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
                st.caption("Purple: Historical closing cutoff rank. Pink dashed: Your rank. Admission likely when cutoff is above your rank.")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2: ANALYTICS
# ═══════════════════════════════════════════════════════════════════════════════
with tab_analytics:
    st.markdown('<div class="section-header">Counseling Analytics & Insights</div>', unsafe_allow_html=True)

    # Filter OC-M 2025 data for analytics
    latest_year = predictor.df['year'].max()
    oc_df = predictor.df[
        (predictor.df['category'] == 'OC') &
        (predictor.df['gender'] == 'M') &
        (predictor.df['year'] == latest_year)
    ]

    if oc_df.empty:
        st.warning("No Open Category data available for the latest year.")
    else:
        # ── Row 1: Competitive Institutions + Popular Branches ──
        a1, a2 = st.columns(2)

        with a1:
            st.markdown(f"#### Most Competitive Institutions ({latest_year})")
            st.caption("Based on the lowest minimum rank (OC General pool).")

            top_cols = oc_df.groupby(['college_code', 'college_name'])['cutoff_rank'].min().reset_index()
            top_cols = top_cols.sort_values(by='cutoff_rank').head(12)
            top_cols['label'] = top_cols['college_code'] + ' — ' + top_cols['college_name'].str[:30]

            fig1 = go.Figure(go.Bar(
                y=top_cols['label'][::-1],
                x=top_cols['cutoff_rank'].astype(int)[::-1],
                orientation='h',
                marker=dict(
                    color=top_cols['cutoff_rank'][::-1],
                    colorscale=[[0, '#6366f1'], [0.5, '#8b5cf6'], [1, '#c4b5fd']],
                    line=dict(width=0)
                ),
                text=top_cols['cutoff_rank'].astype(int)[::-1],
                textposition='outside',
                textfont=dict(size=11, color='#94a3b8'),
                hovertemplate='%{y}<br>Opening Rank: %{x:,}<extra></extra>'
            ))
            fig1.update_layout(
                title=dict(text='', font=dict(size=14)),
                xaxis_title='Opening Cutoff Rank',
                yaxis=dict(tickfont=dict(size=11)),
                bargap=0.3
            )
            apply_plotly_theme(fig1, is_dark, height=440)
            st.plotly_chart(fig1, use_container_width=True, config={'displayModeBar': False})

        with a2:
            st.markdown(f"#### Most Popular Branches ({latest_year})")
            st.caption("Median closing rank across all colleges — lower = more competitive.")

            top_branches = oc_df.groupby(['branch_code', 'branch_name'])['cutoff_rank'].median().reset_index()
            top_branches = top_branches.sort_values(by='cutoff_rank').head(12)
            top_branches['label'] = top_branches['branch_code'] + ' — ' + top_branches['branch_name'].str[:28]

            fig2 = go.Figure(go.Bar(
                y=top_branches['label'][::-1],
                x=top_branches['cutoff_rank'].astype(int)[::-1],
                orientation='h',
                marker=dict(
                    color=top_branches['cutoff_rank'][::-1],
                    colorscale=[[0, '#f472b6'], [0.5, '#ec4899'], [1, '#fda4af']],
                    line=dict(width=0)
                ),
                text=top_branches['cutoff_rank'].astype(int)[::-1],
                textposition='outside',
                textfont=dict(size=11, color='#94a3b8'),
                hovertemplate='%{y}<br>Median Rank: %{x:,}<extra></extra>'
            ))
            fig2.update_layout(
                title=dict(text='', font=dict(size=14)),
                xaxis_title='Median Closing Rank',
                yaxis=dict(tickfont=dict(size=11)),
                bargap=0.3
            )
            apply_plotly_theme(fig2, is_dark, height=440)
            st.plotly_chart(fig2, use_container_width=True, config={'displayModeBar': False})

    # ── Row 2: District Distribution + College Type ──
    st.markdown("<br>", unsafe_allow_html=True)

    b1, b2 = st.columns(2)

    with b1:
        st.markdown("#### Colleges by District")
        st.caption("Number of engineering colleges indexed in each district.")

        dist_counts = (
            predictor.df[['college_code', 'district']]
            .drop_duplicates()
            .groupby('district')
            .size()
            .reset_index(name='count')
            .sort_values(by='count', ascending=False)
        )

        fig3 = go.Figure(go.Bar(
            x=dist_counts['district'],
            y=dist_counts['count'],
            marker=dict(
                color=dist_counts['count'],
                colorscale=[[0, '#1e1b4b'], [0.5, '#6366f1'], [1, '#a5b4fc']],
                line=dict(width=0),
                cornerradius=4
            ),
            text=dist_counts['count'],
            textposition='outside',
            textfont=dict(size=10, color='#94a3b8'),
            hovertemplate='%{x}<br>Colleges: %{y}<extra></extra>'
        ))
        fig3.update_layout(
            xaxis=dict(tickangle=-45, tickfont=dict(size=10)),
            yaxis_title='Number of Colleges',
            bargap=0.25
        )
        apply_plotly_theme(fig3, is_dark, height=400)
        st.plotly_chart(fig3, use_container_width=True, config={'displayModeBar': False})

    with b2:
        st.markdown("#### College Type Distribution")
        st.caption("Government / University vs. Private institutions.")

        type_counts = (
            predictor.df[['college_code', 'college_type']]
            .drop_duplicates()
            .groupby('college_type')
            .size()
            .reset_index(name='count')
        )

        colors_pie = ['#6366f1', '#8b5cf6', '#a78bfa', '#c4b5fd', '#f472b6', '#34d399']

        fig4 = go.Figure(go.Pie(
            labels=type_counts['college_type'],
            values=type_counts['count'],
            hole=0.45,
            marker=dict(colors=colors_pie[:len(type_counts)], line=dict(color=('#0b0f19' if is_dark else '#ffffff'), width=2)),
            textinfo='label+percent',
            textfont=dict(size=13, color=('#e2e8f0' if is_dark else '#0f172a')),
            hovertemplate='%{label}<br>Count: %{value}<br>Share: %{percent}<extra></extra>'
        ))
        fig4.update_layout(
            showlegend=True,
            legend=dict(font=dict(size=12, color=('#94a3b8' if is_dark else '#475569')))
        )
        apply_plotly_theme(fig4, is_dark, height=400)
        st.plotly_chart(fig4, use_container_width=True, config={'displayModeBar': False})


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3: INSTITUTION DIRECTORY
# ═══════════════════════════════════════════════════════════════════════════════
with tab_directory:
    st.markdown('<div class="section-header">Searchable Institution Directory</div>', unsafe_allow_html=True)
    st.caption(f"Explore details, location, and branches for all {num_colleges}+ EAPCET affiliated institutions.")

    col_dict = predictor.get_unique_colleges()
    all_col_codes = sorted(col_dict.keys())

    selected_col_code = st.selectbox(
        "Search by college code or name:",
        options=all_col_codes,
        format_func=lambda x: f"{x} — {col_dict[x]}",
        key="directory_selector"
    )

    if selected_col_code:
        col_rows = predictor.df[predictor.df['college_code'] == selected_col_code]
        latest_year_dir = col_rows['year'].max()
        latest_rows = col_rows[col_rows['year'] == latest_year_dir]

        if latest_rows.empty:
            st.warning("No records found for this college.")
        else:
            first_row = latest_rows.iloc[0]

            d1, d2 = st.columns([1, 1])

            with d1:
                st.markdown(f"### {first_row['college_name']}")
                st.markdown(f"""
                <div class="detail-card">
                    <div class="detail-label">College Code</div>
                    <div class="detail-value">{first_row['college_code']}</div>
                    <div class="detail-label">Location</div>
                    <div class="detail-value">{first_row['place']}, District: {first_row['district']}</div>
                    <div class="detail-label">Co-Education</div>
                    <div class="detail-value">{first_row.get('coed', 'N/A')}</div>
                    <div class="detail-label">Management Type</div>
                    <div class="detail-value">{first_row['college_type']}</div>
                    <div class="detail-label">Affiliation</div>
                    <div class="detail-value">{first_row['affiliation']}</div>
                </div>
                """, unsafe_allow_html=True)

            with d2:
                st.markdown("#### B.Tech Branches Offered")
                branches_offered = latest_rows[['branch_code', 'branch_name']].drop_duplicates().sort_values('branch_code')

                chips_html = ""
                for _, b_row in branches_offered.iterrows():
                    chips_html += f'<span class="branch-chip"><strong>{b_row["branch_code"]}</strong> — {b_row["branch_name"]}</span>\n'

                st.markdown(f'<div style="line-height:2.2;">{chips_html}</div>', unsafe_allow_html=True)

                st.markdown(f"""
                <div style="margin-top:1.2rem; padding: 0.8rem 1rem; background: rgba(99,102,241,0.06);
                            border-radius: 12px; border: 1px solid rgba(99,102,241,0.12);">
                    <span style="font-size:0.82rem; color:#a5b4fc; font-weight:600;">
                        📚 {len(branches_offered)} branches offered &nbsp;·&nbsp; Data from {latest_year_dir}
                    </span>
                </div>
                """, unsafe_allow_html=True)


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer-container">
    <div class="footer-text">
        <strong>Data Source:</strong> Telangana State Council of Higher Education (TSCHE) — EAPCET counseling records (2021–2025)<br>
        <strong>Disclaimer:</strong> Predictions are based on historical trends and Monte Carlo simulations.
        Actual cutoffs may vary. This tool is for informational purposes only and does not guarantee admission.<br>
        <br>
        Built with ❤️ using Streamlit &amp; Plotly &nbsp;·&nbsp;
        <a href="https://github.com" target="_blank">GitHub</a>
    </div>
</div>
""", unsafe_allow_html=True)
