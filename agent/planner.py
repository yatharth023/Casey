"""LLM-backed planner.

Given the current memory and the latest page observation, the planner asks
Groq (via the OpenAI-compatible chat-completions API) for the next
:class:`ActionPlan`. We use JSON mode (``response_format={"type":
"json_object"}``) so the model returns parseable JSON, then validate it
with our Pydantic schema for full type safety. JSON mode is supported on
every Groq model, so swapping models in ``.env`` is friction-free.

The planner is the *only* component that talks to the LLM. Tools never do.
"""

from __future__ import annotations

import json
from typing import Any, Final

from openai import AsyncOpenAI, OpenAIError
from pydantic import ValidationError

from agent.memory import AgentMemory
from agent.models import ActionPlan, ActionType, PageObservation
from utils.config import get_settings
from utils.logger import get_logger

_LOG = get_logger("agent.planner")


class QuotaExhaustedError(RuntimeError):
    """Raised when the LLM API returns a quota / rate-limit error.

    The agent loop treats this as fatal — there is no point retrying
    inside the same run when the daily quota or rate limit is gone.
    Surface it to the operator so they can switch models or top up.
    """


_SYSTEM_PROMPT: Final[str] = """\
You are WebPilot, an autonomous browser-automation planner.

You drive a Playwright browser through a strict tool layer to complete the
user's task. You DO NOT execute code yourself — you decide the next step.

Available tools (one per response):
  - open_browser     : launch the browser (rarely needed, usually pre-done)
  - navigate_to_url  : go to a URL (set 'url')
  - take_screenshot  : capture a screenshot (set 'text_value' = filename label)
  - click_on_screen  : click at pixel (x, y) (set 'coordinates')
  - click_element    : click an element by selector (set 'target_selector')
  - send_keys        : TYPE TEXT into an element. CLEARS the field first,
                       then types. Set 'target_selector' + 'text_value'.
  - press_key        : press a keyboard key WITHOUT clearing the field.
                       'text_value' = key name (e.g. "Enter", "Tab",
                       "Escape", "ArrowDown"). Optional 'target_selector'
                       to focus that element first.
  - scroll           : 'scroll_direction' = up|down, 'scroll_amount' = pixels
  - double_click     : double-click an element (set 'target_selector')
  - verify           : ask the executor to re-read the page state
  - finish           : task complete

Critical patterns:
  * To SUBMIT a search after typing — use 'press_key' with text_value="Enter".
    Do NOT use 'send_keys' with text "\\n" or "\\r"; send_keys clears the
    field first and would erase what you just typed.
  * To CLICK A LINK / VIDEO / BUTTON when you have a selector — use
    'click_element', not 'click_on_screen'. click_on_screen needs pixel
    coordinates which you usually do not know.
  * To click the Nth result in a list — derive a Playwright selector
    like 'ytd-video-renderer:nth-of-type(3) a#video-title' or
    'a#video-title >> nth=2', then use 'click_element'.

Rules:
  * Always include 'thought' (one sentence) and 'reasoning' (one sentence).
  * Choose exactly ONE next_action per response.
  * Prefer the precise selectors offered in the observation when available.
  * The user's task is provided verbatim — read it carefully and act on it.
    Do NOT assume the task involves filling form fields unless the task says so.
  * If 'Required field values' is empty, the task is free-form (e.g. searching,
    clicking, navigating) and you should reason from the task description and
    the page observation alone.
  * When all required field values are filled OR you have completed the
    task as described, return 'finish'.
  * If you are unsure, return 'verify' to re-observe rather than guessing.
"""


# Strict OpenAI-compatible JSON schema. Groq enforces this server-side via
# constrained decoding — the model literally cannot emit invalid JSON or
# the wrong type for a field. Nullable fields are typed as ``[T, "null"]``
# because OpenAI's strict mode does not support a separate "nullable" flag.
# Every property must be listed in ``required`` under strict mode.
_PLAN_JSON_SCHEMA: Final[dict[str, Any]] = {
    "name": "action_plan",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "thought": {"type": "string"},
            "reasoning": {"type": "string"},
            "next_action": {
                "type": "string",
                "enum": [t.value for t in ActionType],
            },
            "target_selector": {"type": ["string", "null"]},
            "text_value": {"type": ["string", "null"]},
            "coordinates": {
                "type": ["array", "null"],
                "items": {"type": "integer"},
                "minItems": 2,
                "maxItems": 2,
            },
            "url": {"type": ["string", "null"]},
            "scroll_direction": {
                "type": ["string", "null"],
                "enum": ["up", "down", None],
            },
            "scroll_amount": {"type": ["integer", "null"]},
            "expected_outcome": {"type": ["string", "null"]},
        },
        "required": [
            "thought",
            "reasoning",
            "next_action",
            "target_selector",
            "text_value",
            "coordinates",
            "url",
            "scroll_direction",
            "scroll_amount",
            "expected_outcome",
        ],
    },
}


class LLMPlanner:
    """Wrapper around an OpenAI-compatible chat API used by the agent.

    Pointed at Groq by default (see ``GROQ_BASE_URL``), but works against
    any OpenAI-compatible endpoint. The planner is intentionally stateless
    — it pulls everything it needs from :class:`AgentMemory` on each call,
    so it can be unit-tested by handing it a frozen memory snapshot.
    """

    def __init__(self, client: AsyncOpenAI | None = None) -> None:
        settings = get_settings()
        self._settings = settings
        self._client = client or AsyncOpenAI(
            api_key=settings.groq_api_key,
            base_url=settings.groq_base_url,
        )
        self._usage_total = {"prompt_tokens": 0, "completion_tokens": 0}
        # None = not tried yet; True/False once we know.
        self._strict_mode_supported: bool | None = None

    # ----------------------------------------------------------------- public
    async def decide_next_action(
        self,
        memory: AgentMemory,
        observation: PageObservation,
    ) -> ActionPlan:
        """Ask the LLM for the next action given current memory + observation.

        Returns a :class:`ActionPlan`. If the call fails or returns malformed
        JSON, we fall back to a deterministic :class:`ActionType.VERIFY` plan
        so the agent can re-observe instead of crashing. Quota / rate-limit
        errors raise :class:`QuotaExhaustedError` so the loop aborts cleanly.
        """
        user_prompt = self._build_user_prompt(memory, observation)
        _LOG.info("Planner: asking %s for next action", self._settings.groq_model)

        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        try:
            response = await self._call_llm(messages)
        except OpenAIError as exc:
            if _is_quota_error(exc):
                msg = (
                    f"Groq quota / rate limit hit on model "
                    f"'{self._settings.groq_model}'. "
                    "Wait for the limit to reset, lower request frequency, "
                    "switch to a different model, or upgrade your plan. "
                    "See https://console.groq.com/docs/rate-limits"
                )
                _LOG.error(msg)
                raise QuotaExhaustedError(msg) from exc
            _LOG.error("LLM call failed: %s — falling back to VERIFY", exc)
            return self._fallback_plan(f"LLM error: {exc}")
        except Exception as exc:  # noqa: BLE001 — network / unexpected
            if _is_quota_error(exc):
                raise QuotaExhaustedError(str(exc)) from exc
            _LOG.error("LLM call failed: %s — falling back to VERIFY", exc)
            return self._fallback_plan(f"LLM error: {exc}")

        self._record_usage(response)
        raw = (response.choices[0].message.content or "").strip()
        _LOG.debug("Planner: raw response = %s", raw)

        try:
            payload = json.loads(_strip_markdown_fence(raw))
            plan = ActionPlan.model_validate(payload)
        except (json.JSONDecodeError, ValidationError) as exc:
            _LOG.error("Planner: invalid JSON from LLM (%s) — falling back", exc)
            return self._fallback_plan(f"Invalid plan JSON: {exc}")

        _LOG.info(
            "Planner decided: %s — %s",
            plan.next_action.value,
            plan.reasoning,
        )
        return plan

    @property
    def total_usage(self) -> dict[str, int]:
        """Cumulative token usage across all planner calls (for the report)."""
        return dict(self._usage_total)

    # -------------------------------------------------- LLM call w/ degradation
    async def _call_llm(self, messages: list[dict[str, str]]) -> Any:
        """Call the chat API using strict JSON schema, degrade if unsupported.

        Strict ``json_schema`` mode forces token-level constrained decoding
        on Groq, so the model *cannot* emit invalid JSON. Some older or
        smaller models don't support it though — when that happens the API
        returns a 400, and we transparently retry once with ``json_object``
        plus an inline schema description.

        We cache the chosen mode after a successful call so future requests
        skip the doomed strict attempt.
        """
        if self._strict_mode_supported is not False:
            try:
                response = await self._client.chat.completions.create(
                    model=self._settings.groq_model,
                    temperature=self._settings.groq_temperature,
                    max_tokens=self._settings.groq_max_tokens,
                    messages=messages,
                    response_format={
                        "type": "json_schema",
                        "json_schema": _PLAN_JSON_SCHEMA,
                    },
                )
                self._strict_mode_supported = True
                return response
            except OpenAIError as exc:
                if _is_quota_error(exc):
                    raise
                if not _looks_like_schema_unsupported(exc):
                    raise
                _LOG.warning(
                    "Model '%s' does not support strict json_schema mode "
                    "(%s). Falling back to json_object + inline schema.",
                    self._settings.groq_model,
                    exc,
                )
                self._strict_mode_supported = False

        # json_object fallback: append the schema to the system prompt so
        # the model still knows what shape to produce.
        fallback_messages = list(messages)
        fallback_messages[0] = {
            "role": "system",
            "content": (
                fallback_messages[0]["content"]
                + "\n\n"
                + _inline_schema_description()
            ),
        }
        return await self._client.chat.completions.create(
            model=self._settings.groq_model,
            temperature=self._settings.groq_temperature,
            max_tokens=self._settings.groq_max_tokens,
            messages=fallback_messages,
            response_format={"type": "json_object"},
        )

    # ---------------------------------------------------------------- helpers
    def _build_user_prompt(self, memory: AgentMemory, observation: PageObservation) -> str:
        """Compose the user-side prompt — task + observation + history."""
        return (
            "TASK\n"
            "----\n"
            f"{memory.task_description}\n\n"
            f"Target URL: {memory.target_url}\n"
            f"Current URL: {memory.current_url or '(not navigated yet)'}\n\n"
            "REQUIRED FIELD VALUES\n"
            "---------------------\n"
            f"{self._format_required_inputs()}\n\n"
            "OBSERVATION (compressed page state)\n"
            "-----------------------------------\n"
            f"{observation.to_prompt_summary()}\n\n"
            "RECENT ACTIONS\n"
            "--------------\n"
            f"{memory.history_summary(5)}\n\n"
            "PROGRESS\n"
            "--------\n"
            f"{self._format_progress(memory)}\n"
            f"  task status        : {memory.task_status.value}\n\n"
            "Decide the single best next action."
        )

    def _format_required_inputs(self) -> str:
        """Render ``TARGET_INPUTS`` for the prompt, or note free-form."""
        inputs = self._settings.target_inputs or {}
        if not inputs:
            return (
                "  (none — this is a free-form task; reason from the task "
                "description + observation alone)"
            )
        return "\n".join(f"  {key:<18} = {value!r}" for key, value in inputs.items())

    def _format_progress(self, memory: AgentMemory) -> str:
        """Render per-field fill progress for the prompt."""
        inputs = self._settings.target_inputs or {}
        if not inputs:
            return "  (no required fields — driven by task description only)"
        return "\n".join(
            f"  {key:<18} filled : {bool(memory.fields_filled.get(key))}"
            for key in inputs
        )

    def _record_usage(self, response: Any) -> None:
        """Accumulate token usage so the report can show LLM cost."""
        try:
            usage = response.usage
            if usage is None:
                return
            self._usage_total["prompt_tokens"] += usage.prompt_tokens or 0
            self._usage_total["completion_tokens"] += usage.completion_tokens or 0
        except AttributeError:
            pass

    @staticmethod
    def _fallback_plan(reason: str) -> ActionPlan:
        """Build a safe default plan when the LLM call fails."""
        return ActionPlan(
            thought="LLM unavailable — re-observe and retry.",
            reasoning=reason,
            next_action=ActionType.VERIFY,
        )


# Module-level helpers --------------------------------------------------------
def _looks_like_schema_unsupported(exc: BaseException) -> bool:
    """Decide whether a 400 error means "this model doesn't do json_schema".

    Groq's exact wording varies; we sniff for the common phrases so a new
    error message doesn't accidentally trap us in the strict path forever.
    """
    text = str(exc).lower()
    if "400" not in text and "bad request" not in text:
        return False
    markers = (
        "json_schema",
        "response_format",
        "structured output",
        "not supported",
        "unsupported",
        "invalid response_format",
        "json_validate_failed",
    )
    return any(marker in text for marker in markers)


def _inline_schema_description() -> str:
    """Render the schema as a human-readable instruction (json_object fallback)."""
    return (
        "Output schema (JSON object with EXACTLY these keys, no extras):\n"
        '  "thought":          string  (one sentence)\n'
        '  "reasoning":        string  (one sentence)\n'
        '  "next_action":      one of '
        + ", ".join(t.value for t in ActionType) + "\n"
        '  "target_selector":  string or null\n'
        '  "text_value":       string or null\n'
        '  "coordinates":      [int,int] or null\n'
        '  "url":              string or null\n'
        '  "scroll_direction": "up" | "down" | null\n'
        '  "scroll_amount":    integer or null\n'
        '  "expected_outcome": string or null\n'
        "ALL string values MUST be wrapped in double quotes. "
        "Return ONLY the JSON object, no markdown fence, no commentary."
    )


def _is_quota_error(exc: BaseException) -> bool:
    """Best-effort detection of quota / rate-limit errors.

    OpenAI-compatible servers signal 429s through ``RateLimitError`` (a
    subclass of ``OpenAIError``) — we recognise that by type, then sniff
    the string form for portability across SDK versions and providers.
    """
    name = type(exc).__name__.lower()
    if "ratelimit" in name or "quota" in name:
        return True
    text = str(exc).lower()
    markers = ("429", "rate limit", "rate_limit", "quota", "resource_exhausted")
    return any(marker in text for marker in markers)


def _strip_markdown_fence(text: str) -> str:
    """Remove a leading/trailing markdown code fence if the LLM added one.

    Some models add ``` ```json ... ``` ``` despite being asked not to;
    strip the wrapper so :func:`json.loads` can parse the payload.
    """
    s = text.strip()
    if s.startswith("```"):
        # Drop the opening fence (with or without language tag) and the
        # closing fence.
        s = s.split("\n", 1)[1] if "\n" in s else ""
        if s.endswith("```"):
            s = s[: -3]
    return s.strip()
