from pathlib import Path
from html import escape

import streamlit as st


# =========================================
# CREDORA — Shared UI Components
# =========================================

# 1. File Path

APP_DIR = Path(__file__).resolve().parents[1]
CSS_PATH = APP_DIR / "assets" / "styles.css"


# 2. Load Shared CSS

def load_styles():
    css = CSS_PATH.read_text(encoding="utf-8")

    st.markdown(
        f"<style>{css}</style>",
        unsafe_allow_html=True
    )


# 3. Model Information

MODEL_INFO = {
    "svm": {
        "name": "Support Vector Machine",
        "short_name": "SVM",
        "color": "#C4D9DF",
        "css_class": "credora-svm"
    },
    "ann": {
        "name": "Artificial Neural Network",
        "short_name": "ANN",
        "color": "#E5B8B5",
        "css_class": "credora-ann"
    },
    "naive_bayes": {
        "name": "Naive Bayes",
        "short_name": "NB",
        "color": "#EBDDAD",
        "css_class": "credora-nb"
    },
    "decision_tree": {
        "name": "Decision Tree",
        "short_name": "DT",
        "color": "#D6CBE2",
        "css_class": "credora-dt"
    }
}


# 4. Page Header

def page_header(title, subtitle=""):
    st.title(title)

    if subtitle:
        st.caption(subtitle)


# 5. Section Header

def section_header(title, description=""):
    st.subheader(title)

    if description:
        st.caption(description)


# 6. Metric Card

def metric_card(label, value, description=""):
    with st.container(border=True):
        st.metric(label=label, value=value)

        if description:
            st.caption(description)


# 7. Model Card

def model_card(model_id):
    model = MODEL_INFO[model_id]

    st.html(
        f"""
        <div class="credora-model-card {model['css_class']}">
            <div style="font-size: 26px; font-weight: 700;">
                {escape(model['short_name'])}
            </div>
            <div style="font-size: 13px; margin-top: 6px;">
                {escape(model['name'])}
            </div>
        </div>
        """
    )


# 8. Empty State

def empty_state(
    title="No predictions yet",
    description="Enter customer information to begin."
):
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.caption(description)


# 9. Page Footer

def page_footer():
    st.divider()

    st.caption(
        "CREDORA · Credit Risk Intelligence · "
        "Educational prototype · Decision support only"
    )

# 10. Top Navigation

NAVIGATION_PAGES = [
    "Overview",
    "Prediction",
    "Performance",
    "About"
]


def _keep_navigation_selection():
    selected = st.session_state.get("credora_page")
    if selected in NAVIGATION_PAGES:
        st.session_state["credora_last_page"] = selected
    else:
        st.session_state["credora_page"] = st.session_state.get("credora_last_page", "Overview")


def _go_to_overview():
    st.session_state["credora_page"] = "Overview"
    st.session_state["credora_last_page"] = "Overview"


def top_navigation():
    if "credora_last_page" not in st.session_state:
        st.session_state["credora_last_page"] = st.session_state.get("credora_page") or "Overview"
    if st.session_state.get("credora_page") not in NAVIGATION_PAGES:
        st.session_state["credora_page"] = st.session_state["credora_last_page"]

    with st.container(key="credora_navigation"):

        brand_col, nav_col, theme_col = st.columns(
            [2, 7, 1],
            vertical_alignment="center"
        )

        with brand_col:
            st.button(
                "*credora.*  \n**CREDIT RISK INTELLIGENCE**",
                key="credora_home",
                type="tertiary",
                width="stretch",
                on_click=_go_to_overview
            )

        with nav_col:
            selected_page = st.segmented_control(
                "Navigation",
                options=NAVIGATION_PAGES,
                selection_mode="single",
                key="credora_page",
                on_change=_keep_navigation_selection,
                label_visibility="collapsed",
                width="stretch"
            )

        with theme_col:
            st.markdown(
                '<div class="credora-theme-placeholder"></div>',
                unsafe_allow_html=True
            )

    return selected_page or st.session_state["credora_last_page"]