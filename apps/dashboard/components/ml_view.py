"""Machine Learning insights and visualizations component for EIKAP."""

import streamlit as st
import pandas as pd


def render_ml_view() -> None:
    """Renders the Machine Learning Insights views.
    
    Displays Customer Churn Predictive Analytics with feature importance
    and Product Recommendation Visualizer with SVD factorization weights.
    """
    st.header("Machine Learning Insights")
    
    tabs = st.tabs(["Customer Churn Analytics", "Product Recommendations"])
    
    with tabs[0]:
        st.subheader("Customer Churn Predictive Analytics")
        st.text_input("Customer Profile Input (JSON or ID)", value="CUST-8492")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Churn Probability Score", "78%")
            st.markdown("### Risk Level: :red[HIGH]")
            
        with col2:
            st.markdown("**SHAP Feature Importance**")
            shap_data = pd.DataFrame({
                "Feature": ["Tenure", "Contract Type", "Monthly Charges", "Support Tickets"],
                "Importance": [0.35, 0.25, 0.20, 0.20]
            })
            st.bar_chart(shap_data.set_index("Feature"))
            
    with tabs[1]:
        st.subheader("Product Recommendation Visualizer")
        st.text_input("User ID Input", value="USER-1042")
        
        st.markdown("**Top 5 Recommended Products (SVD Matrix Factorization)**")
        
        rec_data = pd.DataFrame({
            "Product": ["Premium Support Plan", "Cloud Storage 2TB", "Data Analytics Add-on", "Security Suite Pro", "API Rate Limit Increase"],
            "Confidence Score": ["0.94", "0.88", "0.76", "0.71", "0.65"],
            "SVD Weight (Latent Factor)": [1.42, 1.15, 0.98, 0.85, 0.72]
        })
        st.dataframe(rec_data, use_container_width=True)
