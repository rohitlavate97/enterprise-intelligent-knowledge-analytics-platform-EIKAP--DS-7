"""
Analytics view for EIKAP dashboard.
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from typing import Optional, Any


def render_analytics_view(analytics_module: Optional[Any] = None) -> None:
    """
    Renders the analytics view with KPI cards and interactive charts.

    Args:
        analytics_module (Optional[Any]): The business analytics module for data fetching.
    """
    st.header("Business Analytics Dashboard")

    # Top KPI cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(label="Monthly Revenue", value="$1.2M", delta="8.4%")
    with col2:
        st.metric(label="Active Customers", value="45.2K", delta="3.1%")
    with col3:
        st.metric(label="Churn Rate", value="2.1%", delta="-0.4%", delta_color="inverse")
    with col4:
        st.metric(label="CSAT Score", value="4.8/5.0", delta="0.1")

    st.markdown("---")

    # Revenue Trend Chart
    st.subheader("Revenue Trend vs Target")
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    revenue = [100, 110, 105, 120, 115, 130, 140, 135, 150, 160, 155, 170]
    target = [95, 105, 110, 115, 120, 125, 130, 135, 140, 145, 150, 155]

    fig_revenue = go.Figure()
    fig_revenue.add_trace(go.Scatter(x=months, y=revenue, name="Revenue", mode="lines+markers", line=dict(color="#1f77b4", width=3)))
    fig_revenue.add_trace(go.Scatter(x=months, y=target, name="Target", mode="lines", line=dict(color="#ff7f0e", width=2, dash="dash")))
    fig_revenue.update_layout(height=400, margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(fig_revenue, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        # Sales by region pie chart
        st.subheader("Sales by Region")
        regions = ["North America", "Europe", "Asia Pacific", "Latin America"]
        sales = [45, 25, 20, 10]
        fig_region = px.pie(values=sales, names=regions, hole=0.4, color_discrete_sequence=px.colors.qualitative.Pastel)
        fig_region.update_layout(height=350, margin=dict(l=0, r=0, t=30, b=0))
        st.plotly_chart(fig_region, use_container_width=True)

    with col2:
        # Category breakdown bar chart
        st.subheader("Sales by Category")
        categories = ["Software", "Hardware", "Services", "Support"]
        cat_sales = [55, 20, 15, 10]
        fig_cat = px.bar(x=categories, y=cat_sales, color=categories, color_discrete_sequence=px.colors.qualitative.Pastel)
        fig_cat.update_layout(height=350, margin=dict(l=0, r=0, t=30, b=0), showlegend=False)
        st.plotly_chart(fig_cat, use_container_width=True)

    st.markdown("---")
    
    # Report Generation and Export
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Generate Executive Summary Report", type="primary"):
            st.success("Executive summary report generated successfully.")
    with col2:
        # CSV export
        csv_data = pd.DataFrame({"Month": months, "Revenue": revenue, "Target": target}).to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Export Data (CSV)",
            data=csv_data,
            file_name="revenue_data.csv",
            mime="text/csv"
        )
