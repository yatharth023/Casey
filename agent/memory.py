"""In-process memory for the agent.

Memory holds everything the agent needs to reason about the past:

* the current URL it believes it is on,
* the rolling history of actions and their outcomes,
* screenshots captured so far,
* DOM elements discovered by the executor's smart detection layer,
* free-form "thoughts" emitted by the planner,
* and the overall task progress state.

Keeping this in a single, well-typed object makes the planner's prompt
context easy to assemble and the final report easy to serialise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable

from agent.models import (
    ActionResult,
    ElementDescriptor,
    PageObservation,
    TaskStatus,
)
from utils.helpers import truncate
from utils.logger import get_logger

_LOG = get_logger("agent.memory")


@dataclass
class AgentMemory:
    """Mutable, in-process memory for a single agent run.

    Not thread-safe — the agent loop runs single-threaded asyncio.
    """

    task_description: str = ""
    target_url: str = ""
    current_url: str = ""
    visited_urls: list[str] = field(default_factory=list)
    action_history: list[ActionResult] = field(default_factory=list)
    screenshots: list[str] = field(default_factory=list)
    discovered_elements: dict[str, ElementDescriptor] = field(default_factory=dict)
    thoughts: list[str] = field(default_factory=list)
    task_status: TaskStatus = TaskStatus.PENDING
    fields_filled: dict[str, str] = field(default_factory=dict)
    last_observation: PageObservation | None = None
    started_at: datetime = field(default_factory=datetime.now)

    # ---------------------------------------------------------------- mutations
    def set_current_url(self, url: str) -> None:
        """Record a URL the agent has navigated to."""
        if url and url != self.current_url:
            _LOG.debug("Memory: URL transition %s → %s", self.current_url, url)
            self.current_url = url
            if not self.visited_urls or self.visited_urls[-1] != url:
                self.visited_urls.append(url)

    def record_action(self, result: ActionResult) -> None:
        """Append a completed action to the history."""
        self.action_history.append(result)
        if result.screenshot_path:
            self.screenshots.append(result.screenshot_path)
        _LOG.debug(
            "Memory: recorded %s → %s (%s)",
            result.action.value,
            result.status.value,
            truncate(result.message, 80),
        )

    def remember_element(self, key: str, element: ElementDescriptor) -> None:
        """Cache an element under a logical name (e.g. ``"name_field"``)."""
        self.discovered_elements[key] = element
        _LOG.debug("Memory: remembered element '%s' → %s", key, element.selector)

    def add_thought(self, thought: str) -> None:
        """Persist a planner thought for later inspection / the report."""
        if thought:
            self.thoughts.append(thought)

    def mark_field_filled(self, field_name: str, value: str) -> None:
        """Record that a target form field has been successfully filled.

        ``field_name`` is the logical key from the user's TARGET_INPUTS
        config, *not* a fixed enum — the memory is agnostic to which
        fields a particular task cares about.
        """
        self.fields_filled[field_name] = value
        _LOG.info("Memory: field '%s' filled.", field_name)

    def update_status(self, status: TaskStatus) -> None:
        """Transition the high-level task status."""
        _LOG.info("Memory: task status %s → %s", self.task_status.value, status.value)
        self.task_status = status

    def update_observation(self, observation: PageObservation) -> None:
        """Cache the most recent page observation."""
        self.last_observation = observation
        self.set_current_url(observation.url)

    # ---------------------------------------------------------------- queries
    def recent_actions(self, count: int = 5) -> Iterable[ActionResult]:
        """Iterate over the last ``count`` actions, oldest first."""
        return self.action_history[-count:]

    def history_summary(self, count: int = 5) -> str:
        """Render the last few actions as text for the planner prompt."""
        items = list(self.recent_actions(count))
        if not items:
            return "(no actions yet)"
        return "\n".join(
            f"  {idx + 1}. [{a.status.value}] {a.action.value} — {truncate(a.message, 100)}"
            for idx, a in enumerate(items)
        )

    @property
    def total_steps(self) -> int:
        """Total actions executed so far."""
        return len(self.action_history)
