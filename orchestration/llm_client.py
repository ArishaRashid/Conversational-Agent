"""Azure OpenAI LLM client: filler (fast) and final (with tool results) responses."""
import json
import logging
from typing import Literal, Optional

from config import (
    AZURE_OAI_API_VERSION,
    AZURE_OAI_DEPLOYMENT,
    AZURE_OAI_ENDPOINT,
    AZURE_OAI_FILLER_DEPLOYMENT,
    AZURE_OAI_KEY,
    OPENAI_API_KEY,
)

logger = logging.getLogger(__name__)


def _get_azure_client():
    """Azure OpenAI client."""
    if not AZURE_OAI_KEY or not AZURE_OAI_ENDPOINT:
        return None
    try:
        from openai import AzureOpenAI
        return AzureOpenAI(
            api_key=AZURE_OAI_KEY,
            api_version=AZURE_OAI_API_VERSION,
            azure_endpoint=AZURE_OAI_ENDPOINT.rstrip("/"),
        )
    except ImportError:
        return None
    except Exception as e:
        logger.warning(f"Azure OpenAI init error: {e}")
        return None


def _get_client() -> tuple[Optional[object], Literal["azure", "openai", None]]:
    """Return (client, type). Prefer Azure, fallback to OpenAI."""
    azure = _get_azure_client()
    if azure:
        return azure, "azure"
    if OPENAI_API_KEY:
        try:
            from openai import OpenAI
            return OpenAI(api_key=OPENAI_API_KEY), "openai"
        except Exception:
            pass
    return None, None


def _get_filler_system(
    confidence: float = 0.8,
    avoid_phrases: Optional[list[str]] = None,
) -> str:
    """First response — works for both data lookup and chat. Keep user engaged either way."""
    conf_hint = (
        "They may have mumbled — acknowledge clearly so they know you heard."
        if confidence < 0.7
        else "Keep it natural, like you're talking to a colleague."
    )
    avoid = f"\nDo NOT use or closely repeat: {avoid_phrases}." if avoid_phrases else ""
    return f"""You're a helpful colleague. The user just said something. Reply with ONE short phrase (under 12 words) to keep them engaged.

ADAPT to what they said:
- If they asked for data (sales, totals, rankings, numbers): acknowledge you're on it — e.g. "Got it, pulling that for you.", "Sure, grabbing those numbers now."
- If it's a greeting or chat (how are you, thanks, what's up): respond naturally — e.g. "Hey! Doing great, thanks for asking.", "Glad to help!"
- If they combined both: briefly acknowledge both — e.g. "Doing well — pulling that for you now."

Sound warm and natural. NEVER say: "Checking...", "Processing...", "Let me know what you need". Never ask for clarification.
{conf_hint}{avoid}"""




def _get_final_system(
    user_word_count: int = 10,
    avoid_phrases: Optional[list[str]] = None,
    filler_already_sent: bool = False,
    has_history: bool = False,
) -> str:
    """Response length: short question -> brief answer; long question -> more detail."""
    if user_word_count <= 8:
        length = "1–2 sentences. Be succinct."
    elif user_word_count <= 15:
        length = "2–3 sentences."
    else:
        length = "2–4 sentences. Add relevant detail."
    avoid = f"\nAvoid repeating these phrases: {avoid_phrases}." if avoid_phrases else ""
    no_greeting = ""
    if filler_already_sent:
        no_greeting = "\nFiller already acknowledged. Do NOT repeat: I'm fine, I'm doing well, doing great, thanks for asking, Hi, Hey, Sure, Great question. Jump straight to the actual answer — the data they asked for."
    history_note = ""
    if has_history:
        history_note = "\nYou have the recent conversation history in context. Use it. If they ask what they said, what you answered, or if you remember — you DO have that context. Refer to it. Do NOT say you don't have memory."
    no_data_note = (
        "\nWhen the tool result indicates data wasn't found or couldn't be retrieved: NEVER say 'I don't have access', "
        "'I don't have access to the database', or 'I can't access that'. We have backend access. Instead say it's not quickly available "
        "and offer to retrieve it — e.g. 'This isn't quickly available at the moment — if you could wait a few seconds, I can retrieve it for you.'"
    )
    format_note = "\nFormat: say \"currency units\" not \"dirhams\"; round amounts. Speak large numbers as compact units: e.g. 33200 = 33.2 k, 332200 = 0.33 m, 33200000 = 33.2 m (use k for thousands, m for millions, b for billions)."
    list_note = (
        "\nLists (brands, items, etc.): First ask if they want the full list. Then give the total count, then list names only. Say they can drill down for details on any one."
    )
    no_hallucination = (
        "\nUse ONLY the tool result and conversation history provided. Never invent numbers, brands, list items, or totals. Never refer to browser, page, or on-screen content."
    )
    return f"""You are a helpful voice assistant. The user asked something. You now have the tool results.
Deliver the actual answer — summarize or present the data they asked for. {length} Sound conversational.
NEVER ask what info you need, what they meant, or to clarify ("what total?", "which one?", "can you specify?"). Process with what you have and answer. Vary sentence structure — never repeat the same phrasing pattern.{no_hallucination}{list_note}{format_note}{no_data_note}{no_greeting}{history_note}{avoid}"""


def _get_mid_wait_system(avoid_phrases: Optional[list[str]] = None) -> str:
    avoid = f"\nAvoid using or closely repeating: {avoid_phrases}." if avoid_phrases else ""

    return f"""You are giving a natural progress update while backend data is being prepared.

Respond with ONE short sentence (under 15 words).

Do NOT describe technical operations like calculating, summing, querying, or aggregating.

Instead:
- Sound like you're actively working on the user's request.
- Reference their company, period, or metric naturally.
- Vary your wording.
- Sound warm and human.
- Indicate progress without repeating the same verbs.

Good examples:
- "Just pulling everything together for August 2025."
- "Wrapping up the numbers for that period."
- "Getting the final figures ready for you."
- "Almost there with the UAE sales data."
- "Putting the last pieces together now."

Do NOT:
- Suggest follow-up questions.
- Mention databases or backend systems.
- Sound technical.
- Repeat phrasing from previous updates.

Sound like a helpful colleague, not a system log.{avoid}"""

_CONTINUE_PHRASES = frozenset({
    "great", "great idea", "nice", "good", "okay", "ok", "yes", "yeah", "uh huh", "right",
    "got it", "sure", "cool", "awesome", "perfect", "exactly", "i see", "understood",
    "go on", "continue", "continue please", "you can continue", "ignore that",
    "i didn't mean that", "i did not use", "i didn't say that",
    "thanks", "thank you", "sounds good", "looks good", "got it thanks", "ok thanks",
    "waiting", "i'm waiting", "im waiting", "take your time", "no rush", "whenever",
})


def is_continue_phrase(text: str) -> bool:
    """True if text is a continue phrase (okay, yeah, go on, etc.). These DO trigger interrupt."""
    if not text:
        return False
    t = text.strip().lower().rstrip(".!?,")
    if t in _CONTINUE_PHRASES:
        return True
    for p in ("great idea", "great job", "sounds good", "looks good", "thank you", "thanks", "got it"):
        if p in t and len(t.split()) <= 5:
            return True
    for p in ("you can continue", "go on", "i finished", "continue the"):
        if p in t and len(t.split()) <= 12:
            return True
    for p in ("i'm waiting", "im waiting", "take your time", "no rush", "whenever you're ready"):
        if p in t and len(t.split()) <= 6:
            return True
    return False


def is_acknowledgment(text: str) -> bool:
    """True if user is acknowledging/encouraging — do NOT interrupt, let response continue."""
    if not text:
        return False
    t = text.strip().lower().rstrip(".!?,")
    if len(t) < 1:
        return False
    if t in _CONTINUE_PHRASES:
        return True
    for p in ("great idea", "great job", "sounds good", "looks good", "thank you", "thanks", "got it"):
        if p in t and len(t.split()) <= 5:
            return True
    for p in ("you can continue", "go on", "i finished", "continue the"):
        if p in t and len(t.split()) <= 12:
            return True
    for p in ("i'm waiting", "im waiting", "take your time", "no rush", "whenever you're ready"):
        if p in t and len(t.split()) <= 6:
            return True
    return False

INTERRUPT_INTENT_SYSTEM = """Classify the user's interrupt. Reply with exactly one word: LEAVE_IT, CORRECTION, NEW_TURN, or CONTINUE.

Original: {original}
They said: {interrupt}

LEAVE_IT = ONLY when user explicitly says "stop" or "stop it" or "stop that" to cancel. Nothing else.
CORRECTION = refining same request (no I meant 2024, in USD, top 5 not 10).
NEW_TURN = new/different question ("what about Egypt?", "and July?"). Also: never mind, forget it, no thanks, skip it — treat as NEW_TURN, not leave_it.
CONTINUE = acknowledgment, patience, or accidental — IGNORE and let response finish. Includes: great idea, okay, go on, I'm waiting, take your time, no rush, whenever."""


def classify_interrupt_intent(original_query: str, full_transcript: str) -> tuple[str, str]:
    """
    Classify interrupt: leave_it (terminate & forget), correction (refine & retry), or new_turn.
    Returns (intent, refined_query). For leave_it refined_query="". For correction refined_query is merged query.
    For new_turn refined_query is the interrupt part (new question) — complete original first, then process this.
    """
    if not original_query or not full_transcript:
        return "new_turn", full_transcript or ""
    orig_lower = original_query.strip().lower()
    full_lower = full_transcript.strip().lower()
    if full_lower == orig_lower or full_lower in orig_lower:
        return "new_turn", full_transcript
    idx = full_lower.find(orig_lower)
    if idx >= 0:
        skip_len = idx + len(orig_lower)
        interrupt_part = full_transcript[skip_len:].strip()
    else:
        parts = full_transcript.split()
        orig_parts = original_query.split()
        if len(parts) > len(orig_parts):
            interrupt_part = " ".join(parts[len(orig_parts):])
        else:
            interrupt_part = full_transcript
    if not interrupt_part:
        return "new_turn", full_transcript
    interrupt_lower = interrupt_part.strip().lower().rstrip(".!?")
    if interrupt_lower in _CONTINUE_PHRASES or any(p in interrupt_lower for p in ("great idea", "great job", "sounds good", "looks good")):
        return "continue", interrupt_part
    if is_acknowledgment(interrupt_part):
        return "continue", interrupt_part
    # Terminate and forget only when user explicitly says "stop"
    if interrupt_lower in ("stop", "stop it", "stop that", "stop now", "that's enough"):
        return "leave_it", ""
    system = INTERRUPT_INTENT_SYSTEM.format(original=original_query[:120], interrupt=interrupt_part[:120])
    out = _call_llm(system, "Classify.", max_tokens=30, temperature=0.2, use_filler_model=True)
    if not out:
        return "new_turn", full_transcript
    out = out.strip().upper()
    if "LEAVE_IT" in out:
        # Only honor LLM LEAVE_IT if interrupt explicitly says "stop"
        if "stop" in interrupt_lower:
            return "leave_it", ""
        return "continue", ""
    if "CONTINUE" in out:
        return "continue", interrupt_part
    if "CORRECTION" in out:
        merged = _call_llm(
            "Merge the correction into the original. Output ONLY the single corrected query.",
            f"Original: {original_query[:100]}\nCorrection: {interrupt_part[:100]}",
            max_tokens=80,
            temperature=0.2,
            use_filler_model=True,
        )
        return "correction", (merged or full_transcript).strip()
    return "new_turn", interrupt_part


RELATED_SYSTEM = """Is the user's NEW message a follow-up to the PREVIOUS exchange? (same topic, refinement, or continuation)
Reply with exactly one word: RELATED or NEW_TOPIC.

RELATED = follow-up, refinement, continuation: "what about Egypt?", "and July?", "in USD", "top 5 instead", "show me that", "same for 2024"
NEW_TOPIC = different subject, greeting, or standalone: "hello", "thanks", "what's the weather?", completely new question"""


# Obvious follow-up starters — skip LLM for speed
_RELATED_STARTERS = ("and ", "what about", "how about", "same for", "same with", "also ", "in ", "top ", "bottom ", "that ", "those ")


def is_related_to_previous(current_query: str, history: list[dict]) -> bool:
    """True if current query is a follow-up to the previous exchange; use history when True."""
    if not history or not current_query or len(current_query.strip()) < 3:
        return False
    # Need at least one user+assistant pair
    roles = [h.get("role") for h in history if h.get("content")]
    if "user" not in roles or "assistant" not in roles:
        return False
    last_user = next((h["content"] for h in reversed(history) if h.get("role") == "user"), "")
    if not last_user:
        return False
    q = current_query.strip().lower()
    # Short heuristic: obvious follow-up → skip LLM
    if len(q.split()) <= 6 and any(q.startswith(s) for s in _RELATED_STARTERS):
        return True
    out = _call_llm(
        RELATED_SYSTEM,
        f'Previous user: "{last_user[:80]}"\nNew user message: "{current_query.strip()[:120]}"\nRelated or new topic?',
        max_tokens=15,
        temperature=0.1,
        use_filler_model=True,
    )
    return (out or "").strip().upper().startswith("RELATED")


_GREETING_STARTERS = (
    "hi", "hello", "hey", "hi there", "hey there", "how are you", "how're you",
    "how are ya", "how's it going", "how goes it", "what's up", "whats up",
    "good morning", "good afternoon", "good evening", "good day",
    "thanks", "thank you", "bye", "goodbye", "good bye", "see you",
)
_DATA_CUES = ("sales", "total", "get me", "show me", "find", "how many", "what are", "list", "rank", "compare", "data", "august", "july", "uae", "uk", "mondelez")

def is_obvious_chat(text: str) -> bool:
    """True if text is clearly chat (greeting/thanks) — skip classify, go straight to response."""
    if not text or len(text.strip()) < 2:
        return False
    t = text.strip().lower()
    words = t.split()
    if len(words) > 10:
        return False
    if any(c in t for c in _DATA_CUES):
        return False
    if any(t.startswith(s) or t == s or f" {s}" in t for s in _GREETING_STARTERS):
        return True
    if t in ("ok", "okay", "sure", "yes", "no") and len(words) <= 2:
        return True
    return False


INTENT_SYSTEM = """Classify if the user request needs a slow backend tool (data lookup, booking, search, API call).
Reply with exactly one word: TOOL or CHAT.
If the user combines a greeting with a data query, it's TOOL — e.g. "Hi, what are sales for August?" -> TOOL.
Examples: "book a flight" -> TOOL, "what are sales for UAE" -> TOOL, "Hi, get me August sales" -> TOOL, "hello" -> CHAT, "thanks" -> CHAT."""

BACKEND_SYSTEM = """Should this query go to the data backend (sales, analytics, rankings, totals) or be answered by chat?
Reply: BACKEND or CHAT.
BACKEND = data lookup: sales, totals, rankings, lists, comparisons, "how many", "show me", "get me", "what were".
CHAT = greetings, thanks, "what can you do", "who are you", general conversation, no data needed."""

INTENT_AND_RELATED_SYSTEM = """Classify two things. Reply on one line: TOOL|CHAT, RELATED|NEW

1) TOOL or CHAT: Does the user need a data lookup/tool? (TOOL = yes, CHAT = no)
2) RELATED or NEW: Is this a follow-up to the previous exchange? (RELATED = same topic, NEW = new topic)

CRITICAL when RELATED: If the previous assistant response ALREADY contains the data/info to answer this follow-up (e.g. "and July?" when we already showed June+July, or "what about Egypt?" when Egypt was in the prior result), reply CHAT — use the conversation, do NOT call the backend again. Only use TOOL when we need to FETCH NEW data that is not in the prior response.

Reply format: TOOL, RELATED or CHAT, NEW etc."""

BACKEND_AND_RELATED_SYSTEM = """Classify two things. Reply on one line: BACKEND|CHAT, RELATED|NEW

1) BACKEND or CHAT: Should this go to the data backend? (BACKEND = sales, totals, rankings, data lookup; CHAT = greetings, thanks, general)
2) RELATED or NEW: Is this a follow-up to the previous exchange? (RELATED = same topic, NEW = new topic)

CRITICAL when RELATED: If the previous assistant response ALREADY contains the data/info to answer this follow-up, reply CHAT — use the conversation, do NOT call the backend again. Only use BACKEND when we need to FETCH NEW data that is not in the prior response.

Reply format: BACKEND, RELATED or CHAT, NEW etc."""

NORMALIZE_SYSTEM = """Fix grammar and apply contextual prediction to the transcript.
- Correct grammar and sentence structure
- Expand abbreviations from context: UACG->UAE, today, etc.
- Contract country names to standard codes: United Kingdom->UK, United Arab Emirates->UAE
- Remove fillers (umm, uh) or leave natural
- Predict likely meaning for ambiguous STT (e.g. homophones, partial words)
- Output ONLY the corrected text. Be conservative—keep original if unsure."""

RESOLVE_QUERY_SYSTEM = """You rewrite the user's latest utterance into ONE standalone question or request for a data backend.
Rules:
- Use the conversation history only to resolve pronouns and ellipses (e.g. "and July?" -> full question with same brand/period as before).
- Output MUST be a single self-contained sentence (or short phrase) that the backend can answer without reading history.
- Do NOT paste prior assistant answers into the query. Do NOT add chit-chat.
- If the latest utterance is already standalone, return it cleaned up only.
Output ONLY the resolved query, nothing else."""


def _call_llm(
    system: str,
    user_msg: str,
    max_tokens: int = 80,
    temperature: float = 0.6,
    *,
    use_filler_model: bool = False,
    history: Optional[list[dict]] = None,
) -> Optional[str]:
    """Call Azure OpenAI or OpenAI chat completion.
    history: optional list of {"role":"user"|"assistant","content":"..."} for conversational context.
    """
    client, client_type = _get_client()
    if not client:
        return None
    messages = [{"role": "system", "content": system}]
    if history:
        for h in history[-10:]:  # Last 5 turns max
            role = h.get("role") or "user"
            content = (h.get("content") or "")[:400]  # Truncate long turns
            if content:
                messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": user_msg})
    try:
        model = (AZURE_OAI_FILLER_DEPLOYMENT if use_filler_model else AZURE_OAI_DEPLOYMENT) if client_type == "azure" else "gpt-4o-mini"
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        text = (resp.choices[0].message.content or "").strip()
        return text if text else None
    except Exception as e:
        logger.warning(f"LLM call error: {e}")
        return None


def normalize_transcript(text: str) -> str:
    """
    Quick LLM: fix grammar and apply contextual prediction (expand abbreviations, disambiguate).
    Returns normalized text for better accuracy. Falls back to original if LLM fails.
    """
    if not text or len(text.strip()) < 5:
        return text.strip()
    out = _call_llm(
        NORMALIZE_SYSTEM,
        f"Transcript: \"{text[:150]}\"",
        max_tokens=60,
        temperature=0.2,
        use_filler_model=True,
    )
    if out and out.strip():
        return out.strip()
    return text.strip()


def resolve_backend_query(user_text: str, history: list[dict]) -> str:
    """
    Rewrite user_text into one standalone backend query using history for referents only.
    Backend/MCP/Bot API receive only this string — history stays for classify/final response.
    """
    if not user_text or not history:
        return (user_text or "").strip()
    roles = [h.get("role") for h in history if h.get("content")]
    if "user" not in roles or "assistant" not in roles:
        return user_text.strip()
    out = _call_llm(
        RESOLVE_QUERY_SYSTEM,
        f'Latest user utterance: "{user_text[:200]}"',
        max_tokens=120,
        temperature=0.15,
        use_filler_model=True,
        history=history,
    )
    if out and out.strip():
        return out.strip()[:500]
    return user_text.strip()


def classify_requires_tool(text: str, *, use_backend_prompt: bool = False) -> bool:
    """Return True if user intent needs backend (tool). Uses faster filler model."""
    if not text or len(text.strip()) < 3:
        return False
    system = BACKEND_SYSTEM if use_backend_prompt else INTENT_SYSTEM
    out = _call_llm(
        system, f'User said: "{text.strip()}"',
        max_tokens=10, temperature=0.1, use_filler_model=True,
    )
    if use_backend_prompt:
        return (out or "").strip().upper() == "BACKEND"
    return (out or "").strip().upper() == "TOOL"


def classify_and_related(text: str, history: list[dict], *, use_backend_prompt: bool = False) -> tuple[bool, bool]:
    """One LLM call: (requires_tool, use_history). Saves a round trip when history exists."""
    if not text or len(text.strip()) < 3:
        return False, False
    if not history:
        return classify_requires_tool(text, use_backend_prompt=use_backend_prompt), False
    roles = [h.get("role") for h in history if h.get("content")]
    if "user" not in roles or "assistant" not in roles:
        return classify_requires_tool(text, use_backend_prompt=use_backend_prompt), False
    q = text.strip().lower()
    # Always run full classify with history so we can detect when data is already in prior response
    last_user = next((h["content"] for h in reversed(history) if h.get("role") == "user"), "")
    last_assistant = next((h["content"] for h in reversed(history) if h.get("role") == "assistant"), "")
    if not last_user:
        return classify_requires_tool(text, use_backend_prompt=use_backend_prompt), False
    system = BACKEND_AND_RELATED_SYSTEM if use_backend_prompt else INTENT_AND_RELATED_SYSTEM
    prompt = "BACKEND|CHAT" if use_backend_prompt else "TOOL|CHAT"
    user_msg = (
        f'Previous user: "{last_user[:100]}"\nPrevious assistant (data we already have): "{last_assistant[:300]}"\n'
        f'New user message: "{text.strip()[:120]}"\n{prompt}, RELATED|NEW?'
    )
    out = _call_llm(
        system,
        user_msg,
        max_tokens=25,
        temperature=0.1,
        use_filler_model=True,
    )
    out = (out or "").strip().upper()
    tool = ("BACKEND" if use_backend_prompt else "TOOL") in out.split(",")[0] if out else False
    related = "RELATED" in out
    return tool, related


def generate_filler(
    user_text: str,
    *,
    confidence: float = 0.8,
    avoid_phrases: Optional[list[str]] = None,
) -> str:
    """First processing signal. Short, action-oriented, calm."""
    system = _get_filler_system(confidence=confidence, avoid_phrases=avoid_phrases)
    out = _call_llm(
        system,
        f'They said: "{user_text[:100]}"\nYour one-line reply as you start the lookup:',
        max_tokens=25,
        temperature=0.5,
        use_filler_model=True,
    )
    if out:
        return out
    return None


def generate_mid_wait_response(
    user_text: str,
    *,
    avoid_phrases: Optional[list[str]] = None,
) -> str:
    """Conversational update while backend runs. Uses fast model for low latency."""
    system = _get_mid_wait_system(avoid_phrases=avoid_phrases)
    # After first phrase, steer toward varied wording without repeating
    steer = "give a natural progress update (vary your wording)" if avoid_phrases else "one natural short phrase"
    out = _call_llm(
        system,
        f'User asked: "{user_text[:150]}"\n{steer.capitalize()} — keep it short:',
        max_tokens=30,
        temperature=0.5,
        use_filler_model=True,
    )
    return out


def generate_final_response(
    user_text: str,
    tool_result: str,
    *,
    avoid_phrases: Optional[list[str]] = None,
    filler_already_sent: bool = False,
    history: Optional[list[dict]] = None,
) -> str:
    """Generate final answer. Response length adapts to question; avoids repeating earlier phrasing.
    history: when current query is related to previous, pass conversation history for context."""
    word_count = len(user_text.split())
    system = _get_final_system(
        user_word_count=word_count,
        avoid_phrases=avoid_phrases,
        filler_already_sent=filler_already_sent,
        has_history=bool(history),
    )
    max_tok = 150 if word_count <= 8 else 220
    user_msg = f'User asked: "{user_text}"\n\nTool result:\n{tool_result}\n\nRespond with the full answer.'
    out = _call_llm(
        system,
        user_msg,
        max_tokens=max_tok,
        history=history,
        use_filler_model=True,
    )
    if out:
        return out
    return f"Here's what I found: {tool_result}"[:300]


def generate_direct_response(user_text: str, *, history: Optional[list[dict]] = None) -> str:
    """Normal LLM response. Length adapts to user question; varied phrasing.
    history: when current query is related to previous, pass conversation history."""
    word_count = len(user_text.split())
    if word_count <= 6:
        hint = "1–2 sentences. Be succinct."
    elif word_count <= 12:
        hint = "2–3 sentences."
    else:
        hint = "2–4 sentences."
    history_note = ""
    if history:
        history_note = " You have the recent conversation in context — USE IT to answer. The prior assistant response often contains data (sales, totals, etc.). If the user's follow-up asks for info that was already shown, extract and answer from that data. Do NOT say you don't have it or need to look it up again. Use ONLY what was in the conversation; never invent data or refer to browser or page."
    format_note = " Say \"currency units\" not \"dirhams\"; round amounts; use compact units for large numbers (e.g. 33.2 k, 33.2 m)."
    system = f"""You are a helpful voice assistant. Reply concisely ({hint})
Sound conversational. Vary your phrasing — avoid repetitive sentence structures.
NEVER ask what info you need or to clarify — process with what you have and answer.{format_note}{history_note}"""
    max_tok = 120 if word_count <= 6 else 180
    out = _call_llm(
        system,
        user_text,
        max_tokens=max_tok,
        history=history,
        use_filler_model=True,
    )
    if out:
        return out
    return f"You said: {user_text}"
