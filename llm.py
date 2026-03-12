"""LLM / assistant responses (OpenAI or echo)."""
import logging

from config import OPENAI_API_KEY
from speech import transcribe_stream

logger = logging.getLogger(__name__)


def get_llm_response(text: str) -> str:
    """Get response from OpenAI or echo."""
    if OPENAI_API_KEY:
        try:
            import openai
            client = openai.OpenAI(api_key=OPENAI_API_KEY)
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": text}],
                max_tokens=150,
            )
            return response.choices[0].message.content or text
        except Exception as e:
            logger.warning(f"OpenAI error: {e}, echoing")
    return f"You said: {text}"


def get_response_for_audio(audio_bytes: bytes) -> str:
    """Transcribe audio then get LLM/echo response. Used by WebRTC batch flow."""
    text = transcribe_stream(audio_bytes)
    if not text:
        return ""
    return get_llm_response(text)
