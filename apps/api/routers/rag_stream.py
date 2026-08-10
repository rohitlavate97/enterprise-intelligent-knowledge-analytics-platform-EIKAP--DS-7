"""RAG & Conversational SSE Streaming Router for EIKAP API."""

import json
import asyncio
from typing import Any, AsyncGenerator, Dict, Optional
from fastapi import APIRouter, HTTPException, Request, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from shared.logging import get_logger
from shared.exceptions import PromptInjectionError
from module_registry.registry import module_registry

from apps.api.dependencies import check_rate_limit

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1/rag", tags=["RAG & Conversational Streaming"], dependencies=[Depends(check_rate_limit)])


class RAGQuery(BaseModel):
    query: str
    task: str = "knowledge_assistant"
    top_k: int = 5
    metadata_filter: Optional[Dict[str, Any]] = None


async def event_generator(query: str, task: str, top_k: int, request: Request) -> AsyncGenerator[str, None]:
    """Generates SSE events for RAG response streaming.
    
    Args:
        query: The user query.
        task: RAG task type ('knowledge_assistant', 'document_search', 'multi_doc_qa').
        top_k: Number of retrieved chunks.
        request: FastAPI request to check for client disconnection.
        
    Yields:
        SSE formatted strings (`data: {...}\n\n`).
    """
    try:
        rag_module = module_registry.get("rag_platform")
    except KeyError:
        yield f"data: {json.dumps({'error': 'RAG module not found in registry'})}\n\n"
        yield "data: [DONE]\n\n"
        return

    try:
        # Predict using RAGModule safely offloaded to worker thread
        output = await asyncio.to_thread(
            rag_module.predict,
            {
                "task": task,
                "query": query,
                "top_k": top_k
            }
        )
        
        answer_text = output.answer if hasattr(output, "answer") else str(output)
        citations_data = [c.model_dump() for c in output.citations] if hasattr(output, "citations") else []
        sources_data = output.sources if hasattr(output, "sources") else []
        
        # Stream answer word by word (simulating token-streamed response for RAG chat)
        words = answer_text.split(" ")
        for i, word in enumerate(words):
            if await request.is_disconnected():
                logger.info("Client disconnected during SSE streaming")
                break
                
            chunk_text = word + (" " if i < len(words) - 1 else "")
            event_data = {
                "chunk": chunk_text,
                "progress": round((i + 1) / len(words), 2),
            }
            yield f"data: {json.dumps(event_data)}\n\n"
            await asyncio.sleep(0.02)  # Token streaming delay simulation

        # Final metadata event with citations & sources
        final_event = {
            "completed": True,
            "citations": citations_data,
            "sources": sources_data,
            "confidence": getattr(output, "confidence", 0.0),
        }
        yield f"data: {json.dumps(final_event)}\n\n"

    except PromptInjectionError as pie:
        logger.warning(f"Prompt injection caught in SSE stream: {pie.message}")
        yield f"data: {json.dumps({'error': 'Prompt injection detected. Request rejected.', 'error_code': 'PROMPT_INJECTION_ERROR'})}\n\n"
    except Exception as e:
        logger.error("RAG streaming error", exc_info=True)
        yield f"data: {json.dumps({'error': f'Internal server error during streaming: {str(e)}'})}\n\n"
    finally:
        yield "data: [DONE]\n\n"


@router.post("/stream")
@router.get("/stream")
async def stream_rag(
    request: Request,
    query: Optional[str] = None,
    task: str = "knowledge_assistant",
    top_k: int = 5,
    body: Optional[RAGQuery] = None,
) -> StreamingResponse:
    """Server-Sent Events (SSE) streaming endpoint for RAG interfaces.
    
    Accepts both GET (query params) and POST (JSON body).
    Streams citation-annotated tokens as `data: {"chunk": "..."}\n\n` and terminates with `data: [DONE]\n\n`.
    
    Args:
        request: FastAPI request.
        query: Query string for GET requests.
        task: RAG task type.
        top_k: Top K retrieval parameter.
        body: RAGQuery object for POST requests.
        
    Returns:
        StreamingResponse with text/event-stream media type.
    """
    actual_query = ""
    actual_task = task
    actual_top_k = top_k

    if body and body.query:
        actual_query = body.query
        actual_task = body.task
        actual_top_k = body.top_k
    elif query:
        actual_query = query

    if not actual_query.strip():
        raise HTTPException(status_code=400, detail="Query parameter or body is required.")

    return StreamingResponse(
        event_generator(actual_query, actual_task, actual_top_k, request),
        media_type="text/event-stream"
    )
