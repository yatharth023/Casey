"""Pydantic models used throughout the agent.

These types are the *contract* between layers:

* :class:`ElementDescriptor` is what the executor reports back to the planner
  after scanning the DOM.
* :class:`PageObservation` is the compressed page state given to the LLM —
  never the raw DOM.
* :class:`ActionPlan` is the structured output we demand from the LLM, with
  one of :class:`ActionType` selected.
* :class:`ActionResult` is what every tool returns so the loop can decide
  whether to retry, replan, or move on.
* :class:`ExecutionReport` is the final artefact dumped to ``report.json``.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


# ----------------------------------------------------------------- Enumerations
class ActionType(str, Enum):
    """The closed set of actions the planner may emit.

    Keeping this enum tight (and tied directly to a tool) is how we prevent
    the LLM from inventing exotic actions we cannot execute. ``FINISH`` is
    the terminal action that ends the loop cleanly.
    """

    OPEN_BROWSER = "open_browser"
    NAVIGATE = "navigate_to_url"
    SCREENSHOT = "take_screenshot"
    CLICK = "click_on_screen"
    CLICK_ELEMENT = "click_element"
    SEND_KEYS = "send_keys"
    PRESS_KEY = "press_key"
    SCROLL = "scroll"
    DOUBLE_CLICK = "double_click"
    VERIFY = "verify"
    FINISH = "finish"


class ActionStatus(str, Enum):
    """Outcome of a single tool invocation."""

    SUCCESS = "success"
    FAILURE = "failure"
    RETRY = "retry"
    SKIPPED = "skipped"


class TaskStatus(str, Enum):
    """High-level task progress recorded in memory and the final report."""

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    SUCCESS = "success"
    PARTIAL = "partial"
    FAILED = "failed"


# ------------------------------------------------------------ Element / Page DTOs
class ElementDescriptor(BaseModel):
    """Compact, LLM-friendly description of a single DOM element.

    The DOM is huge; we deliberately keep only the attributes that help the
    planner reason about *which* element to interact with.
    """

    tag: str = Field(..., description="HTML tag, e.g. 'input' or 'textarea'.")
    role: str | None = None
    name: str | None = Field(
        default=None,
        description="The 'name' attribute or accessible name of the element.",
    )
    label: str | None = Field(
        default=None,
        description="Associated <label> text or aria-label.",
    )
    placeholder: str | None = None
    input_type: str | None = Field(default=None, description="HTML 'type' attribute.")
    selector: str = Field(..., description="Best Playwright selector to use.")
    is_visible: bool = True
    is_enabled: bool = True


class PageObservation(BaseModel):
    """Summarised page state passed to the planner.

    The raw DOM is **never** sent to the LLM — only this summary.
    """

    url: str
    title: str
    inputs: list[ElementDescriptor] = Field(default_factory=list)
    textareas: list[ElementDescriptor] = Field(default_factory=list)
    buttons: list[ElementDescriptor] = Field(default_factory=list)
    headings: list[str] = Field(default_factory=list)
    notes: str | None = None

    def to_prompt_summary(self) -> str:
        """Render this observation as a short string for the LLM prompt."""
        lines = [f"URL: {self.url}", f"Title: {self.title}", ""]
        if self.headings:
            lines.append("Headings:")
            lines.extend(f"  - {h}" for h in self.headings[:5])
            lines.append("")
        lines.append("Inputs:")
        if self.inputs:
            for element in self.inputs[:15]:
                lines.append(f"  - {_describe(element)}")
        else:
            lines.append("  (none detected)")
        lines.append("")
        lines.append("Textareas:")
        if self.textareas:
            for element in self.textareas[:10]:
                lines.append(f"  - {_describe(element)}")
        else:
            lines.append("  (none detected)")
        lines.append("")
        lines.append("Buttons:")
        if self.buttons:
            for element in self.buttons[:10]:
                lines.append(f"  - {_describe(element)}")
        else:
            lines.append("  (none detected)")
        if self.notes:
            lines.extend(["", f"Notes: {self.notes}"])
        return "\n".join(lines)


def _describe(element: ElementDescriptor) -> str:
    """Render one element as a single human-readable line for the prompt."""
    parts: list[str] = [f"<{element.tag}>"]
    if element.input_type:
        parts.append(f"type={element.input_type}")
    if element.name:
        parts.append(f"name='{element.name}'")
    if element.label:
        parts.append(f"label='{element.label}'")
    if element.placeholder:
        parts.append(f"placeholder='{element.placeholder}'")
    if element.role:
        parts.append(f"role={element.role}")
    return " ".join(parts) + f"  →  {element.selector}"


# --------------------------------------------------------------------- Planning
class ActionPlan(BaseModel):
    """Structured response we require from the LLM at every planning step.

    The model returns *exactly one* next action. ``thought`` and
    ``reasoning`` are first-class so a viva audience can read the agent's
    chain-of-thought after the fact.
    """

    model_config = ConfigDict(extra="ignore")

    thought: str = Field(..., description="What the agent currently believes.")
    reasoning: str = Field(..., description="Why this action is the right next step.")
    next_action: ActionType
    target_selector: str | None = Field(
        default=None,
        description="Selector for tools that act on a specific element.",
    )
    text_value: str | None = Field(
        default=None,
        description="Text payload, e.g. for send_keys.",
    )
    coordinates: tuple[int, int] | None = Field(
        default=None,
        description="Pixel target for click_on_screen.",
    )
    url: str | None = Field(default=None, description="URL for navigate.")
    scroll_direction: str | None = Field(default=None, description="'up' or 'down'.")
    scroll_amount: int | None = Field(default=None, description="Pixels to scroll.")
    expected_outcome: str | None = Field(
        default=None,
        description="What success looks like — used by the verification layer.",
    )


# ---------------------------------------------------------------- Tool results
class ActionResult(BaseModel):
    """Uniform return value for every tool.

    Tools never raise on expected failure modes (timeout, missing selector).
    They return :class:`ActionResult` with ``status == FAILURE`` so the agent
    can react instead of crashing.
    """

    action: ActionType
    status: ActionStatus
    message: str
    screenshot_path: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)
    started_at: datetime = Field(default_factory=datetime.now)
    finished_at: datetime = Field(default_factory=datetime.now)

    @property
    def succeeded(self) -> bool:
        return self.status is ActionStatus.SUCCESS

    @property
    def duration_seconds(self) -> float:
        return (self.finished_at - self.started_at).total_seconds()


# --------------------------------------------------------------------- Reports
class ExecutionReport(BaseModel):
    """Final artefact serialised to ``report.json`` at the end of a run.

    ``fields_filled`` is a free-form mapping of logical field name to the
    value the agent actually typed. Logical names come from the user's
    ``TARGET_INPUTS`` config, so the report shape adapts to whatever task
    you ran.
    """

    status: TaskStatus
    task: str
    url: str
    execution_time_seconds: float
    started_at: datetime
    finished_at: datetime
    steps: int
    actions: list[ActionResult]
    screenshots: list[str]
    fields_filled: dict[str, str] = Field(default_factory=dict)
    error: str | None = None
    thoughts: list[str] = Field(default_factory=list)
