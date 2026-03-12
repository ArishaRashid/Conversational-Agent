# Voice testing

Voice streaming app: **Azure Speech** (STT + TTS) over **WebSocket**, with **Azure OpenAI** for progressive responses (filler, classify, final answer). Optional **Bot API**, **HTTP backend**, or **MCP** for data queries.

## Requirements

- Python 3.10+
- Azure Speech resource (key + region)
- Azure OpenAI (or compatible endpoint) for LLM calls

## Quick start

```bash
# Clone and enter the repo
cd voice-testing

# Create a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate   # macOS/Linux

# Install dependencies
pip install -r requirements.txt

# Optional: MCP backend
# pip install mcp

# Configure environment
copy .env.example env
# Edit env — set AZURE_SPEECH_KEY, AZURE_SPEECH_REGION, AZURE_OAI_KEY, AZURE_OAI_ENDPOINT, AZURE_OAI_DEPLOYMENT

# Run
python server.py
```

The app loads **`env`** first, then **`.env`** (see `config.py`).

Open in the browser:

- **http://localhost:5000/** — main voice UI (port from `PORT` in env)

Use **`localhost`**, not `0.0.0.0`, in the browser address bar.

## Environment variables

| Variable | Required | Description |
|----------|----------|-------------|
| `AZURE_SPEECH_KEY` | Yes | Azure Speech subscription key |
| `AZURE_SPEECH_REGION` | Yes | e.g. `uaenorth` |
| `AZURE_OAI_KEY` | Yes* | Azure OpenAI API key |
| `AZURE_OAI_ENDPOINT` | Yes* | e.g. `https://<resource>.openai.azure.com/` |
| `AZURE_OAI_DEPLOYMENT` | Yes* | Deployment name (e.g. `gpt-4o-mini`) |
| `PORT` | No | HTTP port (default `5000`) |
| `BOT_API_URL` | No | POST `{question, user_email}` → data answers |
| `BACKEND_HTTP_URL` | No | POST JSON backend for queries |
| `MCP_SERVER_COMMAND` / `MCP_SERVER_ARGS` | No | MCP stdio server (args separated by `\|`) |
| `MCP_TOOL_NAME` | No | Tool to call (default `execute_sql`) |
| `INTERRUPT_MIN_CONFIDENCE` | No | Min STT confidence to interrupt TTS (default `0.90`) |
| `FILLER_INSTANT_MS` | No | Filler timeout ms (default `350`) |

\*Required for LLM features; without them, speech may still stream but orchestration will be limited.

See **`.env.example`** for the full list and optional tuning variables.

## Project layout

| Path | Purpose |
|------|--------|
| `server.py` | Entry point |
| `config.py` | Env loading and settings |
| `routes/` | WebSocket + HTTP routes |
| `orchestration/` | Handler, LLM client, tools, MCP client |
| `speech/` | STT, TTS, audio helpers |
| `static/ws-voice.html` | Browser client |

## Debugging in VS Code

`.vscode/launch.json` includes a **Debug Server** configuration (e.g. port 5002). Start debugging with **F5** after setting `PORT` in the launch env block or in `env`.

## License

Add your license here.
