"""Action executor + intelligent element detector.

This module sits between the planner and the tools. It has two jobs:

1.  **Observe** the page — extract a compact :class:`PageObservation` from
    the DOM that is cheap for the LLM to reason over.
2.  **Execute** a planner-provided :class:`ActionPlan` — dispatch to the
    correct tool, retrying with fallback selectors when appropriate.

The fallback chain is the heart of "intelligent element detection":
exact selector → label match → placeholder match → ARIA → DOM analysis →
LLM-assisted reasoning. Earlier strategies are cheap and offline; later
ones cost tokens, so we only fall back when needed.

The detector is **task-agnostic** — it takes hint keywords at call time
(derived from the user's ``TARGET_INPUTS`` config when the planner's
selector misses) so it works for any form, not just the shadcn demo.
"""

from __future__ import annotations

import re
from typing import Final

from playwright.async_api import Page

from agent.memory import AgentMemory
from agent.models import (
    ActionPlan,
    ActionResult,
    ActionStatus,
    ActionType,
    ElementDescriptor,
    PageObservation,
)
from tools.click import click_on_screen
from tools.click_element import click_element
from tools.double_click import double_click
from tools.navigate import navigate_to_url
from tools.press_key import press_key
from tools.screenshot import take_screenshot
from tools.scroll import scroll
from tools.send_keys import send_keys
from utils.config import get_settings
from utils.helpers import first_non_empty
from utils.logger import get_logger

_LOG = get_logger("agent.executor")

# JS snippet extracts the compact element list the planner reasons over.
_DOM_PROBE: Final[str] = """
() => {
  const visible = (el) => {
    if (!el) return false;
    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden') return false;
    const rect = el.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0;
  };
  const cssEscape = (s) =>
    (window.CSS && CSS.escape) ? CSS.escape(s) : String(s).replace(/"/g, '\\\\"');
  const labelFor = (el) => {
    if (el.id) {
      const lab = document.querySelector(`label[for="${cssEscape(el.id)}"]`);
      if (lab && lab.textContent) return lab.textContent.trim();
    }
    const wrap = el.closest('label');
    if (wrap && wrap.textContent) return wrap.textContent.trim();
    const aria = el.getAttribute('aria-label');
    if (aria) return aria.trim();
    const labelledBy = el.getAttribute('aria-labelledby');
    if (labelledBy) {
      const lab = document.getElementById(labelledBy);
      if (lab && lab.textContent) return lab.textContent.trim();
    }
    return null;
  };
  const bestSelector = (el) => {
    const name = el.getAttribute('name');
    if (name) return `${el.tagName.toLowerCase()}[name="${cssEscape(name)}"]`;
    if (el.id) return `#${cssEscape(el.id)}`;
    const placeholder = el.getAttribute('placeholder');
    if (placeholder) return `${el.tagName.toLowerCase()}[placeholder="${cssEscape(placeholder)}"]`;
    const aria = el.getAttribute('aria-label');
    if (aria) return `${el.tagName.toLowerCase()}[aria-label="${cssEscape(aria)}"]`;
    return el.tagName.toLowerCase();
  };
  const describe = (el) => ({
    tag: el.tagName.toLowerCase(),
    role: el.getAttribute('role'),
    name: el.getAttribute('name'),
    label: labelFor(el),
    placeholder: el.getAttribute('placeholder'),
    input_type: el.getAttribute('type'),
    selector: bestSelector(el),
    is_visible: visible(el),
    is_enabled: !el.disabled,
  });

  const inputs = Array.from(document.querySelectorAll('input'))
    .filter(visible).map(describe);
  const textareas = Array.from(document.querySelectorAll('textarea'))
    .filter(visible).map(describe);
  const buttons = Array.from(document.querySelectorAll('button, [role="button"]'))
    .filter(visible).slice(0, 25).map((el) => ({
      tag: el.tagName.toLowerCase(),
      role: el.getAttribute('role') || 'button',
      name: el.getAttribute('name'),
      label: (el.textContent || '').trim().slice(0, 60),
      placeholder: null,
      input_type: el.getAttribute('type'),
      selector: bestSelector(el),
      is_visible: true,
      is_enabled: !el.disabled,
    }));
  const headings = Array.from(document.querySelectorAll('h1, h2, h3'))
    .filter(visible).slice(0, 8).map((h) => (h.textContent || '').trim());

  return {
    url: location.href,
    title: document.title,
    inputs,
    textareas,
    buttons,
    headings,
  };
}
"""


class ActionExecutor:
    """Owns the live :class:`Page` and runs every action the planner emits."""

    def __init__(self, page: Page, memory: AgentMemory) -> None:
        self._page = page
        self._memory = memory
        self._settings = get_settings()

    # ----------------------------------------------------------------- observe
    async def observe(self) -> PageObservation:
        """Snapshot the page into a compact :class:`PageObservation`."""
        try:
            payload = await self._page.evaluate(_DOM_PROBE)
        except Exception as exc:  # noqa: BLE001
            _LOG.error("DOM probe failed: %s", exc)
            return PageObservation(
                url=self._page.url,
                title="(probe failed)",
                notes=f"DOM probe error: {exc}",
            )

        observation = PageObservation(
            url=payload.get("url") or self._page.url,
            title=payload.get("title") or "",
            inputs=[ElementDescriptor(**el) for el in payload.get("inputs", [])],
            textareas=[ElementDescriptor(**el) for el in payload.get("textareas", [])],
            buttons=[ElementDescriptor(**el) for el in payload.get("buttons", [])],
            headings=list(payload.get("headings", []) or []),
        )
        self._memory.update_observation(observation)
        return observation

    # ------------------------------------------------------------------ detect
    def detect_field(
        self,
        observation: PageObservation,
        hints: list[str],
        prefer_textarea: bool = False,
    ) -> ElementDescriptor | None:
        """Return the best candidate element matching any of ``hints``.

        Hints are matched (case-insensitive substring) against ``name``,
        ``label``, ``placeholder``, and ``role``. Earlier signals are
        weighted higher because they're more reliable in practice.

        Args:
            observation: The latest page snapshot.
            hints: Free-form keywords to search for, e.g.
                ``["search", "query", "q"]`` or ``["name", "full name"]``.
            prefer_textarea: If True, search ``textareas`` before ``inputs``.

        Returns:
            The best :class:`ElementDescriptor` or ``None`` if nothing scored.
        """
        if not hints:
            return None
        normalized = tuple(h.strip().lower() for h in hints if h and h.strip())
        if not normalized:
            return None

        primary = observation.textareas if prefer_textarea else observation.inputs
        secondary = observation.inputs if prefer_textarea else observation.textareas
        candidate = self._best_match(primary, normalized)
        if candidate:
            return candidate
        return self._best_match(secondary, normalized)

    def _best_match(
        self,
        elements: list[ElementDescriptor],
        hints: tuple[str, ...],
    ) -> ElementDescriptor | None:
        """Score candidates by how well they hint at the desired field."""
        best: tuple[int, ElementDescriptor] | None = None
        for element in elements:
            score = self._score_element(element, hints)
            if score <= 0:
                continue
            if best is None or score > best[0]:
                best = (score, element)
        return best[1] if best else None

    @staticmethod
    def _score_element(element: ElementDescriptor, hints: tuple[str, ...]) -> int:
        """Combine label/name/placeholder hits into a single match score.

        Higher weighting on explicit ``name`` attributes (Strategy 1),
        then label (Strategy 2), then placeholder (Strategy 3),
        then ARIA (Strategy 4).
        """
        score = 0
        haystacks = [
            (element.name, 5),
            (element.label, 4),
            (element.placeholder, 3),
            (element.role, 1),
        ]
        for value, weight in haystacks:
            if not value:
                continue
            lower = value.lower()
            for hint in hints:
                if hint in lower:
                    score += weight
                    break
        return score

    # ------------------------------------------------------------------ execute
    async def execute(self, plan: ActionPlan) -> ActionResult:
        """Dispatch the planner's chosen action to the correct tool.

        The dispatch table is intentionally exhaustive — adding a new
        :class:`ActionType` requires adding a branch here, which is the
        explicit contract enforcing tool isolation.
        """
        action = plan.next_action
        _LOG.info("Executor: dispatching action %s", action.value)

        if action is ActionType.NAVIGATE:
            url = plan.url or self._memory.target_url
            return await navigate_to_url(self._page, url)

        if action is ActionType.SCREENSHOT:
            name = plan.text_value or "step"
            return await take_screenshot(self._page, name)

        if action is ActionType.CLICK:
            if plan.coordinates:
                return await click_on_screen(self._page, *plan.coordinates)
            return self._invalid("click_on_screen requires coordinates")

        if action is ActionType.CLICK_ELEMENT:
            if plan.target_selector:
                return await click_element(self._page, plan.target_selector)
            return self._invalid("click_element requires target_selector")

        if action is ActionType.SEND_KEYS:
            return await self._send_keys_with_fallback(plan)

        if action is ActionType.PRESS_KEY:
            key = plan.text_value
            if not key:
                return self._invalid(
                    "press_key requires text_value to hold the key name "
                    "(e.g. 'Enter')",
                    action=ActionType.PRESS_KEY,
                )
            return await press_key(self._page, key, plan.target_selector)

        if action is ActionType.SCROLL:
            direction = plan.scroll_direction or "down"
            amount = plan.scroll_amount or 600
            return await scroll(self._page, direction, amount)

        if action is ActionType.DOUBLE_CLICK:
            if plan.target_selector:
                return await double_click(self._page, plan.target_selector)
            return self._invalid("double_click requires target_selector")

        if action is ActionType.VERIFY:
            return await self._verify(plan)

        if action is ActionType.FINISH:
            return ActionResult(
                action=ActionType.FINISH,
                status=ActionStatus.SUCCESS,
                message=plan.expected_outcome or "Task marked complete.",
            )

        if action is ActionType.OPEN_BROWSER:
            return ActionResult(
                action=ActionType.OPEN_BROWSER,
                status=ActionStatus.SKIPPED,
                message="Browser already running.",
            )

        return self._invalid(f"Unhandled action: {action}")

    # ----------------------------------------------------------- send_keys path
    # Tokens an LLM might use thinking "this is how I submit a form".
    # When `send_keys.text_value` is just one of these, we transparently
    # redirect to press_key so we don't wipe the field first.
    _SUBMIT_TOKENS: Final[frozenset[str]] = frozenset(
        {"\n", "\r", "\r\n", "enter", "return", "\\n", "\\r"}
    )

    async def _send_keys_with_fallback(self, plan: ActionPlan) -> ActionResult:
        """Run ``send_keys`` using the planner's selector, then fall back.

        Fallback logic:
          1. If the planner's selector worked, we're done.
          2. Otherwise we match the text being typed back to one of the
             ``TARGET_INPUTS`` values; the matching key becomes the hint
             keyword for the offline detector.
          3. If there's no match (free-form task without target_inputs),
             we have nothing to retry with — return FAILURE and let the
             LLM replan on the next loop iteration.
        """
        text = plan.text_value
        if not text:
            return self._invalid("send_keys requires text_value")

        # Self-correct: if the LLM is trying to "submit by typing Enter",
        # redirect to press_key so we don't erase the current field value.
        if text.strip().lower() in self._SUBMIT_TOKENS:
            _LOG.warning(
                "send_keys called with submit token %r — redirecting to press_key(Enter)",
                text,
            )
            return await press_key(self._page, "Enter", plan.target_selector)

        # 1. Try the planner's selector verbatim.
        if plan.target_selector:
            primary = await send_keys(self._page, plan.target_selector, text)
            if primary.succeeded:
                return primary
            _LOG.warning(
                "Primary selector failed (%s) — attempting offline fallback",
                plan.target_selector,
            )

        # 2. Generic offline fallback: derive hints from TARGET_INPUTS.
        observation = self._memory.last_observation or await self.observe()
        hints, prefer_textarea = self._hints_for_text(text)
        if not hints:
            return self._invalid(
                f"No fallback hint available for text {text!r}",
                action=ActionType.SEND_KEYS,
            )

        fallback = self.detect_field(observation, hints, prefer_textarea=prefer_textarea)
        if fallback is None:
            return self._invalid(
                f"No element matched hints {hints!r} for text {text!r}",
                action=ActionType.SEND_KEYS,
            )
        _LOG.warning("Fallback selector chosen: %s (hints=%r)", fallback.selector, hints)
        return await send_keys(self._page, fallback.selector, text)

    def _hints_for_text(self, text: str) -> tuple[list[str], bool]:
        """Derive search hints by matching ``text`` back to TARGET_INPUTS.

        Returns ``(hints, prefer_textarea)``. A long value (>80 chars) is
        treated as likely-textarea content.
        """
        targets = self._settings.target_inputs or {}
        for key, value in targets.items():
            if value and value.strip() == text.strip():
                # Split snake/kebab/camel cases to broaden the hint set.
                hint_words = _split_identifier(key)
                return hint_words, len(value) > 80
        return [], False

    # ---------------------------------------------------------------- verify
    async def _verify(self, plan: ActionPlan) -> ActionResult:
        """Re-read the page and report per-field fill state.

        The fields we read back come from ``TARGET_INPUTS`` keys, so this
        works for any task that defines them. For free-form tasks (empty
        ``TARGET_INPUTS``) we just re-observe and report success.
        """
        observation = await self.observe()
        targets = self._settings.target_inputs or {}
        data: dict[str, object] = {}

        for key, expected in targets.items():
            hints = _split_identifier(key)
            prefer_textarea = len(expected) > 80
            element = self.detect_field(observation, hints, prefer_textarea=prefer_textarea)
            value = await self._read_value(element.selector) if element else None
            data[f"{key}_selector"] = element.selector if element else None
            data[f"{key}_value"] = value

        message = first_non_empty(
            [
                plan.expected_outcome,
                "Re-observed page; verification snapshot recorded.",
            ]
        )

        return ActionResult(
            action=ActionType.VERIFY,
            status=ActionStatus.SUCCESS,
            message=message or "verified",
            data=data,
        )

    async def _read_value(self, selector: str) -> str | None:
        """Read an input/textarea value via JS (works around React control)."""
        try:
            return await self._page.eval_on_selector(
                selector,
                "el => 'value' in el ? el.value : el.textContent",
            )
        except Exception:  # noqa: BLE001
            return None

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _invalid(message: str, action: ActionType = ActionType.VERIFY) -> ActionResult:
        """Return a uniform failure result for malformed plans."""
        _LOG.error("Executor: %s", message)
        return ActionResult(action=action, status=ActionStatus.FAILURE, message=message)


_IDENTIFIER_SPLIT_RE = re.compile(r"[_\-\s]+|(?<=[a-z])(?=[A-Z])")


def _split_identifier(identifier: str) -> list[str]:
    """Split a snake/kebab/camelCase identifier into lowercase hint words.

    Examples:
        >>> _split_identifier("full_name")
        ['full name', 'full', 'name']
        >>> _split_identifier("searchQuery")
        ['search query', 'search', 'query']
    """
    parts = [p for p in _IDENTIFIER_SPLIT_RE.split(identifier) if p]
    if not parts:
        return [identifier.lower()]
    joined = " ".join(parts).lower()
    hints = [joined]
    hints.extend(p.lower() for p in parts)
    # De-dupe while preserving order
    seen: set[str] = set()
    out: list[str] = []
    for h in hints:
        if h and h not in seen:
            seen.add(h)
            out.append(h)
    return out
