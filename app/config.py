"""Application settings, loaded from environment variables and the .env file.

Field names map to upper-case environment variables (``ollama_model`` ->
``OLLAMA_MODEL``). See .env.example for the documented set of variables.

The project holds no secrets: the LLM is a local Ollama model, so there is no
API key to configure, print or leak.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for both the REST API and the agent."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Local LLM via Ollama. No API key and no other secret is involved: the
    # model runs on this machine, so the defaults are enough to start.
    # qwen3:8b, not the smaller qwen3:4b: 4b never emits a tool call on the turn
    # after a ToolMessage, so it cannot deliver the AgentResponse structured output.
    ollama_model: str = "qwen3:8b"
    ollama_base_url: str = "http://127.0.0.1:11434"

    # Local REST API the tools talk to over real HTTP.
    api_base_url: str = "http://127.0.0.1:8000"
    http_timeout: float = 10.0

    log_level: str = "INFO"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings instance."""
    return Settings()
