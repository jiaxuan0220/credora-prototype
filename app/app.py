import importlib
import sys
from pathlib import Path
import streamlit as st

# Resolve project root and prevent app/app.py double-execution import conflicts
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent

if str(APP_DIR) in sys.path:
    sys.path.remove(str(APP_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.model_registry import get_model_registry  # noqa: E402
from app.utils.ui_components import load_styles, top_navigation  # noqa: E402


def _render_placeholder(title: str, module_path: str, owner: str) -> None:
    st.title(title)
    st.info(f"This page (`{module_path}`) is currently under development by **{owner}**.")


def _load_and_run_page(module_name: str, func_name: str, title: str, owner: str, *args) -> None:
    try:
        mod = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        # Distinguish between the target page module itself missing vs. a missing dependency inside it
        if exc.name == module_name:
            _render_placeholder(title, module_name, owner)
        else:
            st.error(f"Dependency import error while loading `{module_name}`: {exc}")
        return
    except Exception as exc:
        st.error(f"Failed to import `{module_name}` ({type(exc).__name__}): {exc}")
        return

    render_fn = getattr(mod, func_name, None)
    if not callable(render_fn):
        st.error(f"Module `{module_name}` is missing required function `{func_name}()`.")
        return

    try:
        render_fn(*args)
    except Exception as exc:
        st.error(f"Runtime error inside `{func_name}()` ({type(exc).__name__}): {exc}")


def main() -> None:
    st.set_page_config(
        page_title="Credit Card Default Prediction",
        page_icon="💳",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    load_styles()

    # Hide Streamlit's automatic multipage navigation so only our single 4-page menu is shown
    st.markdown(
        """
        <style>
            [data-testid="stSidebarNav"] {display: none !important;}
        </style>
        """,
        unsafe_allow_html=True,
    )

    registry = get_model_registry()

    # Top navigation
    navigation_mapping = {
        "Overview": "Overview",
        "Prediction": "Multi-Model Prediction",
        "Performance": "Model Performance",
        "About": "About & Limitations",
    }

    selected_page = navigation_mapping[top_navigation()]

    if selected_page == "Overview":
        _load_and_run_page("app.pages.overview", "render_overview", "Overview", "Xin Lun")
    elif selected_page == "Multi-Model Prediction":
        _load_and_run_page(
            "app.pages.single_predict",
            "render_prediction",
            "Multi-Model Prediction",
            "Le Yi",
            registry,
        )
    elif selected_page == "Model Performance":
        _load_and_run_page(
            "app.pages.performance",
            "render_performance",
            "Model Performance",
            "Sydney",
        )
    elif selected_page == "About & Limitations":
        _load_and_run_page("app.pages.about", "render_about", "About & Limitations", "Xin Lun")

if __name__ == "__main__":
    main()

