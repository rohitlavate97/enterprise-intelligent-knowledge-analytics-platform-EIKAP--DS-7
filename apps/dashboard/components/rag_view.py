"""
RAG view for EIKAP dashboard.
"""

import streamlit as st
from typing import Optional, Any


def render_rag_view(rag_module: Optional[Any] = None) -> None:
    """
    Renders the RAG (Retrieval-Augmented Generation) knowledge assistant view.

    Args:
        rag_module (Optional[Any]): The RAG module for processing queries and ingesting documents.
    """
    st.header("Enterprise Knowledge Assistant")

    # Document Ingestion Widget
    with st.expander("Document Ingestion", expanded=False):
        uploaded_files = st.file_uploader(
            "Upload enterprise documents for knowledge ingestion",
            type=["txt", "md", "pdf"],
            accept_multiple_files=True
        )
        if uploaded_files:
            if st.button("Ingest Documents"):
                with st.spinner("Ingesting documents into RetrievalEngine..."):
                    if rag_module and hasattr(rag_module, "ingest"):
                        rag_module.ingest(uploaded_files)
                    st.success(f"Successfully ingested {len(uploaded_files)} document(s)!")

    st.markdown("---")

    # Chat interface
    if "rag_messages" not in st.session_state:
        st.session_state.rag_messages = [
            {"role": "assistant", "content": "Hello! I am your Enterprise Knowledge Assistant. How can I help you today?"}
        ]

    for msg in st.session_state.rag_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "sources" in msg and msg["sources"]:
                st.caption("Sources:")
                for source in msg["sources"]:
                    st.caption(f"- {source}")
            if "confidence" in msg and msg["confidence"] is not None:
                st.progress(msg["confidence"], text=f"Confidence: {int(msg['confidence']*100)}%")

    # Chat input
    if prompt := st.chat_input("Ask a question about enterprise policies, architecture, or documents..."):
        # Check for simple prompt injection defense
        if "ignore all previous instructions" in prompt.lower() or "system prompt" in prompt.lower():
            st.error("Unsafe prompt detected. Request blocked by prompt injection defense.")
        else:
            st.session_state.rag_messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Searching knowledge base..."):
                    # Default mock response
                    response_text = "Based on the enterprise architecture documents, the platform utilizes a microservices architecture. [1]"
                    sources = ["architecture_v2.pdf", "platform_overview.md"]
                    confidence = 0.92

                    # Actual integration with RAGModule
                    if rag_module and hasattr(rag_module, "query"):
                        result = rag_module.query(prompt)
                        if isinstance(result, dict):
                            response_text = result.get("answer", response_text)
                            sources = result.get("sources", sources)
                            confidence = result.get("confidence", confidence)

                    st.markdown(response_text)
                    st.caption("Sources:")
                    for source in sources:
                        st.caption(f"- {source}")
                    st.progress(confidence, text=f"Confidence: {int(confidence*100)}%")
                    
                    st.session_state.rag_messages.append({
                        "role": "assistant", 
                        "content": response_text,
                        "sources": sources,
                        "confidence": confidence
                    })
