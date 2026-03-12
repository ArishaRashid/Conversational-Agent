"""
MCP client for backend tool execution.
Routes queries: LLM direct response vs backend (MCP/HTTP) based on LLM decision.
Bot API: POST {question, user_email} -> {response, category, ...} with 1-day response cache.
"""
import asyncio
import hashlib
import json
import logging
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Response cache: {(normalized_question_hash, user_email): (response, expires_at)}
_response_cache: dict[tuple[str, str], tuple[str, float]] = {}
_CACHE_LOCK = asyncio.Lock()


def _cache_key(question: str, user_email: str) -> tuple[str, str]:
    """Normalize question for cache key (lowercase, strip, collapse whitespace)."""
    q = " ".join((question or "").strip().lower().split())
    h = hashlib.sha256(q.encode()).hexdigest()[:32]
    return (h, user_email or "")

# Optional MCP - only load when used
_mcp_session = None


def _get_mcp_session():
    """Lazy init MCP client session."""
    global _mcp_session
    if _mcp_session is not None:
        return _mcp_session
    try:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        _mcp_session = ("stdio", StdioServerParameters, stdio_client)
        return _mcp_session
    except ImportError:
        return None


async def call_mcp_tool(
    server_command: str,
    server_args: list[str],
    tool_name: str,
    arguments: dict[str, Any],
) -> Optional[str]:
    """
    Call an MCP tool via stdio transport. Returns tool result as string or None.
    """
    session_info = _get_mcp_session()
    if not session_info:
        logger.warning("MCP SDK not installed: pip install mcp")
        return None
    _, stdio_params_cls, stdio_client_cls = session_info
    try:
        params = stdio_params_cls(command=server_command, args=server_args)
        async with stdio_client_cls(params) as (read, write):
            from mcp import ClientSession
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments=arguments)
                if result and result.content:
                    parts = []
                    for c in result.content:
                        if hasattr(c, "text"):
                            parts.append(c.text)
                        elif isinstance(c, dict) and "text" in c:
                            parts.append(c["text"])
                    return "\n".join(parts) if parts else str(result)
    except Exception as e:
        logger.exception(f"MCP tool call error: {e}")
    return None


async def call_backend_http(url: str, user_query: str, **kwargs) -> Optional[str]:
    """
    POST user query to backend HTTP endpoint. Expects JSON {query, ...} -> {result} or text.
    """
    try:
        import aiohttp
        async with aiohttp.ClientSession() as session:
            payload = {"query": user_query, **kwargs}
            async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=30)) as resp:
                if resp.status != 200:
                    return None
                ct = resp.headers.get("Content-Type", "")
                if "application/json" in ct:
                    data = await resp.json()
                    return data.get("result", data.get("data", str(data)))
                return await resp.text()
    except Exception as e:
        logger.exception(f"Backend HTTP error: {e}")
    return None


async def call_bot_api(
    question: str,
    user_email: str,
    *,
    cache_ttl_hours: float = 24,
) -> Optional[str]:
    """
    POST to bot API {question, user_email} -> {response}. Uses 1-day cache by default.
    """
    from config import BOT_API_URL

    if not BOT_API_URL or not question:
        return None
    email = user_email or ""
    key = _cache_key(question, email)
    now = time.time()
    if cache_ttl_hours > 0:
        async with _CACHE_LOCK:
            if key in _response_cache:
                resp, expires = _response_cache[key]
                if now < expires:
                    logger.info("[CACHE] Hit for question (1-day TTL)")
                    return resp
                del _response_cache[key]
    try:
        import aiohttp
        payload = {"question": question.strip(), "user_email": email}
        async with aiohttp.ClientSession() as session:
            async with session.post(
                BOT_API_URL,
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=aiohttp.ClientTimeout(total=300),
            ) as resp:
                if resp.status != 200:
                    logger.warning(f"Bot API status {resp.status}")
                    return None
                data = await resp.json()
                result = data.get("response", data.get("result", ""))
                if isinstance(result, str) and result:
                    if cache_ttl_hours > 0:
                        async with _CACHE_LOCK:
                            _response_cache[key] = (result, now + cache_ttl_hours * 3600)
                    return result
                return str(data) if data else None
    except Exception as e:
        logger.exception(f"Bot API error: {e}")
    return None


def should_use_backend(user_text: str) -> bool:
    """Quick heuristic: does this look like a backend/tool query?"""
    if not user_text or len(user_text.strip()) < 4:
        return False
    t = user_text.lower()
    cues = ("what", "how many", "show", "get", "find", "sales", "total", "list", "check", "query", "data")
    return any(c in t for c in cues)
