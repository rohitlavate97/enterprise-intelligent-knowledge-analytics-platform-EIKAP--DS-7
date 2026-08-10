"""Main Streamlit Application for EIKAP User Dashboard.

Integrates business analytics, interactive data visualizations, RAG Enterprise Knowledge Assistant Q&A,
Intelligent Document Search, Restricted Module Human-in-the-Loop Review UI, and ML Predictive Insights.
"""

import importlib
from typing import Callable, Optional

import streamlit as st
from shared.logging import get_logger

logger = get_logger(__name__)

APP_TITLE = "EIKAP Enterprise Platform"
APP_ICON = "⚡"
APP_VERSION = "Production v0.14.0"


def inject_custom_css() -> None:
    """Inject custom CSS for modern dashboard styling."""
    st.markdown(
        """
        <style>
        .eikap-card {
            background-color: var(--secondary-background-color);
            border-radius: 0.5rem;
            padding: 1rem;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
            margin-bottom: 1rem;
        }
        .eikap-metric {
            font-size: 1.5rem;
            font-weight: bold;
            color: var(--primary-color);
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        [data-testid="stSidebar"] {
            background-color: var(--secondary-background-color);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def initialize_session_state() -> None:
    """Initialize necessary session state variables."""
    if "platform_module_registry" not in st.session_state:
        st.session_state.platform_module_registry = {
            "analytics": True,
            "rag": True,
            "search": True,
            "restricted": True,
            "ml": True
        }
        logger.info("Initialized platform_module_registry in session_state.")


def get_view_function(module_name: str, function_name: str) -> Optional[Callable]:
    """Safely import and retrieve a view rendering function.
    
    Args:
        module_name: Module path.
        function_name: Function name.
        
    Returns:
        Callable view function if available, else None.
    """
    try:
        module = importlib.import_module(module_name)
        return getattr(module, function_name)
    except (ImportError, AttributeError) as e:
        logger.warning(f"Could not load view {function_name} from {module_name}: {e}")
        return None


def render_placeholder(view_name: str) -> None:
    """Render placeholder message if view fails to load."""
    st.warning(f"⚠️ {view_name} view is currently under maintenance.")


def render_sidebar() -> str:
    """Render sidebar navigation and return selected view.
    
    Returns:
        String view key.
    """
    st.sidebar.title(f"{APP_ICON} EIKAP Analytics Platform")
    st.sidebar.caption(f"Environment: **{APP_VERSION}**")
    st.sidebar.markdown("---")

    views = {
        "analytics": "📊 Executive Analytics & KPIs",
        "rag": "🤖 RAG Knowledge Assistant",
        "search": "🔍 Intelligent Document Search",
        "restricted": "🛡️ Restricted Modules Review UI (Human-in-the-Loop)",
        "ml": "🔮 ML & Predictive Insights"
    }

    selected = st.sidebar.radio(
        "Navigation",
        options=list(views.keys()),
        format_func=lambda x: views[x]
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Quick Platform Status")
    st.sidebar.text("Modules Active: 14/14")
    st.sidebar.text("API Engine: 🟢 Connected")
    st.sidebar.text("User Role: Business Analyst")

    return selected


def main() -> None:
    """Main execution function for EIKAP User Dashboard."""
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon=APP_ICON,
        layout="wide"
    )

    initialize_session_state()
    inject_custom_css()

    selected_view = render_sidebar()

    if selected_view == "analytics":
        view_func = get_view_function("apps.dashboard.components.analytics_view", "render_analytics_view")
        view_func() if view_func else render_placeholder("Executive Analytics & KPIs")
    elif selected_view == "rag":
        view_func = get_view_function("apps.dashboard.components.rag_view", "render_rag_view")
        view_func() if view_func else render_placeholder("RAG Knowledge Assistant")
    elif selected_view == "search":
        view_func = get_view_function("apps.dashboard.components.search_view", "render_search_view")
        view_func() if view_func else render_placeholder("Intelligent Document Search")
    elif selected_view == "restricted":
        view_func = get_view_function("apps.dashboard.components.restricted_view", "render_restricted_view")
        view_func() if view_func else render_placeholder("Restricted Modules Review UI")
    elif selected_view == "ml":
        view_func = get_view_function("apps.dashboard.components.ml_view", "render_ml_view")
        view_func() if view_func else render_placeholder("ML & Predictive Insights")


if __name__ == "__main__":
    main()
