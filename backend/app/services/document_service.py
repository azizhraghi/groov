import logging
import asyncio
from app.services.session_store import get_or_create_session
from app.services.llm_service import call_ollama

logger = logging.getLogger(__name__)

# Track RAG ingestion status per session
_rag_status = {}   # session_id -> {"status": "processing"|"ready"|"error", "filename": str}


def set_rag_status(session_id: str, status: dict):
    _rag_status[session_id] = status


def get_rag_status(session_id: str) -> dict:
    return _rag_status.get(session_id, {"status": "none"})


def _extract_topic_from_pdf(pdf_path: str) -> str:
    """Extract the main subject/topic from the first page of the PDF."""
    try:
        from app.rag.pdf_utils import extract_text_from_pdf
        pages = extract_text_from_pdf(pdf_path)
        if not pages:
            return ""

        # Take first page text (and a bit of second page if available)
        first_page_text = pages[0].get("text", "")[:800]
        if len(pages) > 1:
            first_page_text += "\n" + pages[1].get("text", "")[:400]

        if not first_page_text.strip():
            return ""

        # Use Ollama to extract the topic
        prompt = f"""Read the following excerpt from a course document and identify the MAIN SUBJECT or TOPIC being taught. 
Return ONLY the topic name in a few words (e.g., "Sequence Diagrams in UML", "Cell Biology", "Linear Algebra").
Do NOT explain anything. Just the topic name.

Document excerpt:
{first_page_text}

Topic name:"""

        # Run async function from sync context
        loop = asyncio.new_event_loop()
        topic = loop.run_until_complete(call_ollama(prompt))
        loop.close()

        # Clean up the response
        topic = topic.strip().strip('"').strip("'").strip(".")
        # Take just the first line in case model rambles
        topic = topic.split("\n")[0].strip()
        if len(topic) > 80:
            topic = topic[:80]

        return topic
    except Exception as e:
        logger.error(f"Topic extraction failed: {e}")
        return ""


def run_ingestion(save_path: str, session_id: str, filename: str):
    """Run heavy RAG ingestion in a background thread so the API responds fast."""
    try:
        from app.rag.ingest import ingest_pdf
        logger.info(f"[BG] Starting RAG ingestion for {filename}...")
        ingest_pdf(save_path)

        # Mark session as RAG-ready
        session = get_or_create_session(session_id)
        session["has_rag_context"] = True

        # Auto-detect topic from first page of PDF
        detected_topic = _extract_topic_from_pdf(save_path)
        if detected_topic:
            session["auto_topic"] = detected_topic
            set_rag_status(session_id, {"status": "ready", "filename": filename, "detected_topic": detected_topic})
            logger.info(f"[BG] RAG ingestion complete. Detected topic: '{detected_topic}'")
        else:
            set_rag_status(session_id, {"status": "ready", "filename": filename})
            logger.info(f"[BG] RAG ingestion complete for {filename}")
    except Exception as e:
        set_rag_status(session_id, {"status": "error", "filename": filename, "error": str(e)})
        logger.error(f"[BG] RAG ingestion failed for {filename}: {e}")
