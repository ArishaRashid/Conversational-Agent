"""Tool execution: streaming partial results + full result. Bot API, MCP, backend."""
import asyncio
import logging
import random
import time
from typing import AsyncIterator, Optional

from config import (
    BACKEND_HTTP_URL,
    BOT_API_URL,
    BOT_API_USER_EMAIL,
    BACKEND_CACHE_TTL_HOURS,
    MCP_SERVER_ARGS,
    MCP_SERVER_COMMAND,
    MCP_TOOL_NAME,
    TOOL_MOCK_MIN_SEC,
    TOOL_MOCK_MAX_SEC,
)

logger = logging.getLogger(__name__)
# Frequent updates so user hears progress, not silence
PARTIAL_INTERVAL_SEC = 0.7


def _quick_tool_likely(text: str) -> bool:
    """Fast heuristic: text might need a tool (no LLM)."""
    if not text or len(text.strip()) < 4:
        return False
    t = text.lower()
    cues = ("what", "how many", "book", "show", "get", "find", "instances", "sales", "total", "list", "check", "tell")
    return any(c in t for c in cues)


async def run_tool_async(user_text: str) -> str:
    """Run tool, return full result. For backward compat."""
    result = None
    async for part, is_final in run_tool_stream(user_text):
        if is_final:
            result = part
    return result or _final_result(user_text)


def _final_result(user_text: str) -> str:
    """Fallback when no backend (Bot API, HTTP, MCP) returned data. Be explicit so the LLM does not elaborate or invent."""
    logger.warning("Backend returned no data; using fallback message. Check BOT_API_URL, BACKEND_HTTP_URL, or MCP config.")
    return (
        "[No data from backend.] The request could not be fulfilled right now. "
        "Say you couldn't retrieve that and suggest they try again or rephrase."
    )


async def _run_backend(user_text: str, *, history: Optional[list] = None) -> str:
    """Execute via Bot API (with cache), MCP, or HTTP backend."""
    if BOT_API_URL:
        from orchestration.mcp_client import call_bot_api
        result = await call_bot_api(
            user_text,
            BOT_API_USER_EMAIL,
            cache_ttl_hours=BACKEND_CACHE_TTL_HOURS,
        )
        if result:
            return result
    if BACKEND_HTTP_URL and not BOT_API_URL:
        from orchestration.mcp_client import call_backend_http
        result = await call_backend_http(BACKEND_HTTP_URL, user_text)
        if result:
            return result
    if MCP_SERVER_COMMAND and MCP_SERVER_ARGS:
        from orchestration.mcp_client import call_mcp_tool
        from orchestration.llm_client import _call_llm
        # Text-to-SQL (or pass-through) for execute_sql
        sql_or_query = _call_llm(
            "Convert the user's natural language request into a single cypher neo4j query . Output ONLY the query, nothing else.",
            f"User asked: {user_text[:150]}",
            max_tokens=80,
            temperature=0.1,
        )
        query = (sql_or_query or user_text).strip()
        result = await call_mcp_tool(
            MCP_SERVER_COMMAND,
            MCP_SERVER_ARGS,
            MCP_TOOL_NAME,
            {"query": query},
        )
        if result:
            return result
    return _final_result(user_text)


async def run_tool_stream(
    user_text: str,
    *,
    timing_state: Optional[dict] = None,
    history: Optional[list] = None,
) -> AsyncIterator[tuple[str | None, bool]]:
    """
    Yield (None, False) ticks while backend runs — handler generates LLM conversational updates.
    Final yield is (result, True). Uses Bot API, MCP, or HTTP backend.
    """
    backend_start = time.perf_counter()
    backend_task = asyncio.create_task(_run_backend(user_text, history=history))
    first_tick = True
    while not backend_task.done():
        if not first_tick:
            await asyncio.sleep(PARTIAL_INTERVAL_SEC)
        first_tick = False
        if backend_task.done():
            break
        yield (None, False)  # Handler generates LLM conversational update
    result = await backend_task
    if timing_state and "_timing" in timing_state:
        elapsed_ms = (time.perf_counter() - backend_start) * 1000
        timing_state["_timing"]["phases"]["backend"] = round(elapsed_ms, 1)
    yield (result, True)
