import json
import re
import logging
from app.services.llm_service import call_ollama

logger = logging.getLogger(__name__)

STRUGGLE_KEYWORDS = [
    "don't understand", "confused", "lost", "what?", "huh",
    "i don't get", "not sure", "what does", "what is", "help",
    "don't know", "no idea", "wrong", "mistake", "je comprends pas",
    "pas compris", "c'est quoi",
]

async def analyze_emotion(user_message: str, camera_emotion: str = "neutral") -> dict:
    """
    Combine text sentiment + camera expression into a unified emotional state.
    """
    prompt = f"""You are the EMOTIONAL INTELLIGENCE ENGINE of a study group AI.
Analyze the student's message AND physical expression to classify into ONE final emotional state.

SAD        → "I can't do this", "I give up", physical sadness
CONFUSED   → genuinely lost, "I don't get it", physical confusion
HAPPY      → "I got it!", breakthrough moment, physical smiling 
STRESSED   → "exam tomorrow", time pressure, anxiety, physical tension
FRUSTRATED → "this makes no sense", repeated failure, physical anger
TIRED      → "I'm exhausted", "can't focus", physical fatigue
CONFIDENT  → strong correct answers, teaching tone
NEUTRAL    → no strong emotion

Also classify intensity: low | medium | high.

CRITICAL: If the camera shows distress (SAD, STRESSED, FRUSTRATED) or breakthrough (HAPPY), 
that emotion should be the final emotion EVEN IF the text is neutral.

Student Message: "{user_message}"
Camera Expression: "{camera_emotion.upper()}"

Return JSON only:
{{"emotion": "SAD|CONFUSED|HAPPY|STRESSED|FRUSTRATED|TIRED|CONFIDENT|NEUTRAL", "intensity": "low|medium|high", "trigger": "brief reason"}}"""

    try:
        raw = await call_ollama(prompt)
        cleaned = re.sub(r"```json\s*", "", raw)
        cleaned = re.sub(r"```\s*", "", cleaned)
        json_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if json_match:
            return json.loads(json_match.group())
    except Exception as e:
        logger.error(f"Emotion analysis failed: {e}")

    return {"emotion": "NEUTRAL", "intensity": "low", "trigger": "analysis unavailable"}


async def detect_struggle(user_message: str, recent_history: str, topic: str) -> dict:
    """
    Detect if the student is struggling — triggers adaptive deep understanding mode.
    """
    # Fast keyword check first (no LLM call needed)
    lower = user_message.lower()
    keyword_match = any(k in lower for k in STRUGGLE_KEYWORDS)

    if not keyword_match:
        return {"struggling": False}

    # If keywords matched, confirm with LLM
    prompt = f"""You are an educational AI monitoring a student's understanding.

Topic: {topic}
Student's recent message: "{user_message}"
Recent conversation: {recent_history[-500:] if recent_history else "No history yet."}

Is this student showing signs of confusion or struggle?
Respond with JSON only: {{"struggling": true/false, "reason": "brief reason", "weak_area": "specific concept if struggling"}}"""

    try:
        raw = await call_ollama(prompt)
        cleaned = re.sub(r"```json\s*", "", raw)
        cleaned = re.sub(r"```\s*", "", cleaned)
        json_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if json_match:
            return json.loads(json_match.group())
    except Exception as e:
        logger.error(f"Struggle detection failed: {e}")

    # Fallback: if keywords matched, assume struggling
    return {"struggling": keyword_match, "reason": "keyword match", "weak_area": topic}
