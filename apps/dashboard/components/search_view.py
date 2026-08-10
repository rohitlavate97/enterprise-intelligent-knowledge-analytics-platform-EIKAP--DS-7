"""Search view component for EIKAP dashboard."""

import streamlit as st
from typing import Optional


def render_search_view() -> None:
    """Renders the semantic search interface for document exploration.
    
    Includes search bar, top k slider, category filters, and results display
    with relevance bars and metadata.
    """
    st.header("Semantic Document Search")
    
    col1, col2 = st.columns([3, 1])
    with col1:
        query = st.text_input("Enter search keywords or passage query...")
    with col2:
        top_k = st.slider("Top K Results", min_value=1, max_value=20, value=5)
        
    category = st.selectbox(
        "Category Filter", 
        ["All", "Architecture", "Policies", "Operations", "Security"]
    )
    
    if st.button("Search"):
        if query:
            st.markdown("### Search Results")
            for i in range(top_k):
                with st.container(border=True):
                    st.markdown(f"**Result {i+1}** - Chunk ID: `chunk_{100+i}`")
                    st.markdown(f"*Source Path:* `/documents/{category.lower() if category != 'All' else 'general'}/doc_{i+1}.pdf`")
                    relevance = max(0.1, 1.0 - (i * 0.15))
                    st.progress(relevance, text=f"Relevance Score: {relevance:.2f}")
                    st.info(f"Snippet text for result {i+1} matching the query '{query}' goes here. This demonstrates how the passage context is presented to the user.")
        else:
            st.warning("Please enter a query to search.")
