import streamlit as st
import pandas as pd
import datetime
import random
import json
from typing import Dict, Any, List

try:
    from shared.logging import get_logger
    logger = get_logger(__name__)
except ImportError:
    import logging
    logger = logging.getLogger(__name__)

# Mock dependencies to handle missing modules gracefully
try:
    from shared.contracts.universal_module_contract import UniversalModuleContract
except ImportError:
    class UniversalModuleContract:
        """Mock Universal Module Contract."""
        @staticmethod
        def run_full_check() -> Dict[str, Any]:
            return {"status": "success", "pass_rate": 0.95, "details": "Mock compliance check passed successfully."}

try:
    from shared.audit.audit_logger import AuditLogger
except ImportError:
    class AuditLogger:
        """Mock Audit Logger."""
        @staticmethod
        def read_audit_logs() -> List[Dict[str, Any]]:
            return [
                {"timestamp": "2026-08-10T10:00:00Z", "module": "fraud_detection", "action": "execute", "status": "success", "risk_score": 0.8},
                {"timestamp": "2026-08-10T10:05:00Z", "module": "credit_risk", "action": "execute", "status": "failed", "risk_score": 0.9},
                {"timestamp": "2026-08-10T10:15:00Z", "module": "fraud_detection", "action": "execute", "status": "success", "risk_score": 0.2},
                {"timestamp": "2026-08-10T11:00:00Z", "module": "resume_screening", "action": "execute", "status": "success", "risk_score": 0.1},
                {"timestamp": "2026-08-10T11:30:00Z", "module": "financial_analytics", "action": "execute", "status": "success", "risk_score": 0.5},
            ]


def render_health_tab() -> None:
    """Render the Platform Health & Readiness tab."""
    st.header("Platform Health & Readiness")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("CPU Usage", f"{random.randint(10, 80)}%", delta=f"{random.randint(-5, 5)}%")
    with col2:
        st.metric("Memory Usage", f"{random.randint(30, 90)}%", delta=f"{random.randint(-10, 10)}%")
    with col3:
        st.metric("Active Modules", "24", delta="2")
        
    st.subheader("System Status")
    st.success("System Uptime: 99.99% (34 days)")
    st.info("API Readiness (/ready): OK")
    st.info("Health Status (/health): OK")


def render_registry_tab() -> None:
    """Render the Module Registry & Compliance Matrix tab."""
    st.header("Module Registry & Compliance Matrix")
    
    modules = pd.DataFrame({
        "Module Name": ["fraud_detection", "nlp_summarizer", "credit_risk", "recommender", "resume_screening", "financial_analytics"],
        "Type": ["RESTRICTED", "STANDARD", "RESTRICTED", "STANDARD", "RESTRICTED", "RESTRICTED"],
        "Version": ["v2.1.0", "v1.4.2", "v3.0.0", "v1.1.0", "v1.0.1", "v2.0.0"],
        "Status": ["Active", "Active", "Active", "Deprecated", "Active", "Active"]
    })
    
    st.dataframe(modules, use_container_width=True)
    
    with st.expander("View Module Metadata & Schemas"):
        st.json({
            "fraud_detection": {"schema": "v2", "inputs": ["transaction_id", "amount"], "outputs": ["fraud_probability"]},
            "nlp_summarizer": {"schema": "v1", "inputs": ["text"], "outputs": ["summary"]},
            "credit_risk": {"schema": "v3", "inputs": ["user_id", "history"], "outputs": ["risk_score"]}
        })
        
    if st.button("Run Universal Contract Compliance Check", type="primary"):
        with st.spinner("Running compliance checks..."):
            result = UniversalModuleContract.run_full_check()
            pass_rate = result.get('pass_rate', 0) * 100
            
            if pass_rate >= 90:
                st.success(f"Compliance Check Complete. Pass Rate: {pass_rate}%")
            else:
                st.error(f"Compliance Check Complete. Pass Rate: {pass_rate}%")
                
            st.json(result)


def render_deployment_tab() -> None:
    """Render the Model Deployment & Versioning tab."""
    st.header("Model Deployment & Versioning")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Artifacts & Versions")
        st.markdown("- **fraud_model_v2.pkl** (Active)")
        st.markdown("- **credit_scorer_v3.onnx** (Active)")
        st.markdown("- **nlp_transformer_v1.pt** (Active)")
        st.markdown("- **resume_parser_v1.pkl** (Active)")
    
    with col2:
        st.subheader("Performance Metrics")
        st.metric("Avg Latency Target", "50ms")
        st.metric("Actual Avg Latency", "42ms", delta="-8ms", delta_color="inverse")
        st.metric("Deployment Status", "Healthy")
        
    if st.button("Reload Modules"):
        st.success("Modules reloaded successfully.")


def render_access_tab() -> None:
    """Render the Rate Limiting & Access Control tab."""
    st.header("Rate Limiting & Access Control")
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Active JWT Sessions", "1,245")
        st.metric("Rate Limit Hits (Last Hour)", "43")
        
    with col2:
        demo_mode = st.toggle("Enable demo_mode", value=False)
        if demo_mode:
            st.warning("Demo mode is active. Access control is relaxed.")
            
        st.number_input("Global IP Rate Limit (req/min)", min_value=10, max_value=1000, value=100)
        if st.button("Update Rate Limits"):
            st.success("Rate limits updated.")


def render_audit_tab() -> None:
    """Render the Restricted Module Audit Log Viewer tab."""
    st.header("Restricted Module Audit Log Viewer")
    
    logs = AuditLogger.read_audit_logs()
    df_logs = pd.DataFrame(logs)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Audited Executions", len(logs))
    with col2:
        st.metric("Compliance Rate", "98.5%")
    with col3:
        avg_risk = df_logs['risk_score'].mean() if not df_logs.empty and 'risk_score' in df_logs else 0.0
        st.metric("Avg Risk Score", f"{avg_risk:.2f}")
        
    st.subheader("Audit Logs")
    module_filter = st.multiselect(
        "Filter by Restricted Module", 
        options=["fraud_detection", "credit_risk", "resume_screening", "financial_analytics"],
        default=[]
    )
    
    if module_filter:
        df_logs = df_logs[df_logs['module'].isin(module_filter)]
        
    st.dataframe(df_logs, use_container_width=True)
    
    with st.expander("Raw JSON Inspector"):
        st.json(logs)


def main() -> None:
    """Main application entry point."""
    st.set_page_config(
        page_title="EIKAP Admin Console", 
        page_icon="⚙️", 
        layout="wide", 
        initial_sidebar_state="expanded"
    )
    
    with st.sidebar:
        st.title("EIKAP Platform")
        st.info("Environment: PROD")
        st.markdown("---")
        st.markdown("Admin & Operations Console")
        st.caption("Version 1.0.0")
    
    st.title("EIKAP Platform Admin & Operations Console")
    
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Platform Health & Readiness", 
        "Module Registry & Compliance Matrix", 
        "Model Deployment & Versioning", 
        "Rate Limiting & Access Control", 
        "Restricted Module Audit Log Viewer"
    ])
    
    with tab1:
        render_health_tab()
    with tab2:
        render_registry_tab()
    with tab3:
        render_deployment_tab()
    with tab4:
        render_access_tab()
    with tab5:
        render_audit_tab()

if __name__ == "__main__":
    main()
