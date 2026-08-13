"""Natural-language wrapper over a local task-management REST API.

Package layout:
    config.py       settings loaded from .env
    api.py          FastAPI service with the four task endpoints
    http_client.py  httpx-based client used by the tools (real HTTP calls)
    tools.py        LangChain tools exposed to the agent
    agent.py        agent assembly and the fixed response contract
"""
