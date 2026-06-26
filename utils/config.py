"""Centralised configuration loaded from environment variables.

All tunables — credentials, target task, browser knobs, retry policy — live
here so the rest of the codebase never reads ``os.environ`` directly.

A single ``Settings`` instance is exposed through :func:`get_settings` and
cached, so importing modules always see the same configuration object.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Strongly-typed configuration container backed by environment variables.

    Pydantic performs validation and coercion automatically. Fields with
    defaults can be omitted from the ``.env`` file.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ------------------------------------------------------------------ Groq
    # Groq exposes an OpenAI-compatible API so we drive it with the
    # ``openai`` SDK pointed at Groq's base URL.
    groq_api_key: str = Field(
        default="",
        description="Groq API key used by the planner.",
    )
    groq_model: str = Field(
        default="openai/gpt-oss-20b",
        description=(
            "Groq chat model used for reasoning and planning. Default is "
            "openai/gpt-oss-20b because it supports strict JSON schema mode "
            "(server-side constrained decoding). Llama-3.x models work too, "
            "but only via the json_object fallback path (less reliable). "
            "See https://console.groq.com/docs/structured-outputs#supported-models."
        ),
    )
    groq_base_url: str = Field(
        default="https://api.groq.com/openai/v1",
        description=(
            "OpenAI-compatible base URL. Override to swap providers "
            "(e.g. direct OpenAI, OpenRouter, Together)."
        ),
    )
    groq_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    groq_max_tokens: int = Field(default=1024, gt=0)

    # ------------------------------------------------------------ Target task
    target_url: str = Field(
        default="https://ui.shadcn.com/docs/forms/react-hook-form",
        description="URL the agent should drive.",
    )
    target_task: str = Field(
        default=(
            "Locate the Name and Description form fields on the page, "
            "fill them with the configured values, verify the values, "
            "and capture screenshots."
        ),
        description=(
            "Free-form task description handed to the LLM planner. "
            "Override in .env to ask the agent to do anything else."
        ),
    )
    target_inputs: dict[str, str] = Field(
        default_factory=lambda: {
            "name": "John Doe",
            "description": (
                "AI-powered browser automation agent built using "
                "Playwright and OpenAI."
            ),
        },
        description=(
            "Optional mapping of logical field name -> value the agent "
            "should type. Keys double as hint keywords for the offline "
            "fallback detector. Set TARGET_INPUTS in .env as a JSON "
            "object, e.g. '{\"search\":\"lofi hip hop\"}'. Leave empty "
            "if your task does not involve form input."
        ),
    )

    # ---------------------------------------------------------------- Browser
    browser_headless: bool = Field(default=False)
    browser_slow_mo_ms: int = Field(default=50, ge=0)
    browser_viewport_width: int = Field(default=1440, gt=0)
    browser_viewport_height: int = Field(default=900, gt=0)
    page_timeout_ms: int = Field(default=30_000, gt=0)
    browser_keep_open_after_run: bool = Field(
        default=True,
        description=(
            "When true (default), the agent leaves Chromium open after the "
            "task finishes — the script waits until you close the window "
            "manually before exiting. Ignored in headless mode."
        ),
    )

    # ------------------------------------------------------------------ Agent
    agent_max_steps: int = Field(default=20, gt=0)
    agent_retry_attempts: int = Field(default=3, gt=0)
    agent_retry_base_delay: float = Field(default=1.0, gt=0)

    # ---------------------------------------------------------------- Logging
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_dir: Path = Field(default=Path("logs"))
    screenshots_dir: Path = Field(default=Path("screenshots"))
    report_path: Path = Field(default=Path("report.json"))

    # -------------------------------------------------------------- Validators
    @field_validator("log_dir", "screenshots_dir", mode="after")
    @classmethod
    def _ensure_dir_exists(cls, value: Path) -> Path:
        """Create runtime directories on first access so the app never fails
        because a folder is missing."""
        value.mkdir(parents=True, exist_ok=True)
        return value

    @field_validator("target_url", mode="after")
    @classmethod
    def _normalize_url(cls, value: str) -> str:
        """Auto-prepend ``https://`` if the user typed a bare hostname.

        Playwright's ``page.goto`` rejects URLs without a scheme, so
        ``TARGET_URL=www.youtube.com`` would otherwise fail silently and
        leave the agent staring at ``about:blank``.
        """
        if not value:
            return value
        value = value.strip()
        if "://" in value:
            return value
        return f"https://{value}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide :class:`Settings` singleton.

    The result is cached so repeated calls are cheap and consistent.
    """
    return Settings()
