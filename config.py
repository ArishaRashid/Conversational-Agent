"""Application configuration from environment."""
import os
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv

if not load_dotenv("env"):
    load_dotenv(".env")

# Azure Speech
SPEECH_KEY = os.getenv("AZURE_SPEECH_KEY")
SPEECH_REGION = os.getenv("AZURE_SPEECH_REGION", "uaenorth")
SPEECH_VOICE = os.getenv("AZURE_SPEECH_VOICE", "en-US-NancyNeural")

# Azure audio format (16 kHz, 16-bit, mono PCM)
AZURE_SAMPLE_RATE = 16000
AZURE_CHANNELS = 1
AZURE_BITS = 16
BROWSER_SAMPLE_RATE = 48000

# Optional: OpenAI API (legacy)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Azure OpenAI (for LLM - progressive response)
AZURE_OAI_KEY = os.getenv("AZURE_OAI_KEY") or os.getenv("azure-oai-key")
AZURE_OAI_ENDPOINT = os.getenv("AZURE_OAI_ENDPOINT") or os.getenv("azure-oai-endpoint")
AZURE_OAI_DEPLOYMENT = os.getenv("AZURE_OAI_DEPLOYMENT") or os.getenv("azure-oai-deployment", "gpt-4o-mini")
# Faster model for filler/classify (gpt-4o-mini recommended; 35-turbo legacy). Falls back to main deployment.
AZURE_OAI_FILLER_DEPLOYMENT = os.getenv("AZURE_OAI_FILLER_DEPLOYMENT") or os.getenv("azure-oai-turbo-deployment") or AZURE_OAI_DEPLOYMENT
AZURE_OAI_API_VERSION = os.getenv("AZURE_OAI_API_VERSION", "2024-02-15-preview")

# Server
PORT = int(os.getenv("PORT", "5000"))

# Batch / silence
CHUNK_DURATION_SEC = int(os.getenv("CHUNK_DURATION_SEC", "2"))
DEBUG_SAVE_AUDIO = os.getenv("DEBUG_SAVE_AUDIO", "").lower() in ("1", "true", "yes")

# Filler personality: low, medium, high (warmth level for fill-the-air acknowledgments)
FILLER_WARMTH = (os.getenv("FILLER_WARMTH", "medium") or "medium").lower().strip()
# Instant filler when LLM filler takes too long (ms). 0 = disabled.
FILLER_INSTANT_MS = int(os.getenv("FILLER_INSTANT_MS", "350"))

# Server-side noise reduction: high-pass filter to remove low-frequency rumble (e.g. AC, fans)
# Set NOISE_REDUCTION=1 to enable
NOISE_REDUCTION = os.getenv("NOISE_REDUCTION", "").lower() in ("1", "true", "yes")

# MCP / Backend: tool execution (routing uses fast classify, not MCP)
# MCP stdio: command to run MCP server (e.g. npx, python)
MCP_SERVER_COMMAND = os.getenv("MCP_SERVER_COMMAND", "").strip()
MCP_SERVER_ARGS = [
    a.strip() for a in (os.getenv("MCP_SERVER_ARGS", "") or "").split("|") if a.strip()
]
# Backend HTTP: POST query, get result. Simpler than MCP when you have a REST API.
BACKEND_HTTP_URL = os.getenv("BACKEND_HTTP_URL", "").strip()
# Bot API: POST {question, user_email} -> {response, category, ...}. When set, used for data queries.
BOT_API_URL = os.getenv("BOT_API_URL", "").strip()
BOT_API_USER_EMAIL = os.getenv("BOT_API_USER_EMAIL", "product-testing@transmed.com").strip()
# Response cache: TTL in hours (0 = disabled). Same question returns cached answer.
BACKEND_CACHE_TTL_HOURS = float(os.getenv("BACKEND_CACHE_TTL_HOURS", "24"))
# MCP tool name for SQL (execute_sql, query, etc.)
MCP_TOOL_NAME = os.getenv("MCP_TOOL_NAME", "execute_sql").strip() or "execute_sql"

# Interrupt: user reclaims floor while bot speaks (instant when STT has clear speech)
INTERRUPT_SPEECH_MS = int(os.getenv("INTERRUPT_SPEECH_MS", "0"))
INTERRUPT_CHECK_INTERVAL_MS = int(os.getenv("INTERRUPT_CHECK_INTERVAL_MS", "10"))
INTERRUPT_MIN_CONFIDENCE = float(os.getenv("INTERRUPT_MIN_CONFIDENCE", "0.90"))

# Tool mock duration (when no MCP/HTTP backend): min/max seconds
TOOL_MOCK_MIN_SEC = float(os.getenv("TOOL_MOCK_MIN_SEC", "1.0"))
TOOL_MOCK_MAX_SEC = float(os.getenv("TOOL_MOCK_MAX_SEC", "2.5"))

# Floor: poll interval (sec) and min silence for FINALIZE (ms)
FLOOR_POLL_INTERVAL_SEC = float(os.getenv("FLOOR_POLL_INTERVAL_SEC", "0.1"))
FLOOR_FINALIZE_SILENCE_MS = int(os.getenv("FLOOR_FINALIZE_SILENCE_MS", "500"))

# Concurrency
BATCH_POOL_SIZE = 3
executor = ThreadPoolExecutor(max_workers=4)