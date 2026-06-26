"""The high-level :class:`BrowserAgent` that orchestrates the whole run.

This is where the **Observe → Think → Plan → Act → Verify** loop lives. The
agent is the only object the entry-point (``main.py``) needs to know about;
it owns the browser session, the memory, the planner, and the executor.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from pathlib import Path

from agent.executor import ActionExecutor
from agent.memory import AgentMemory
from agent.models import (
    ActionPlan,
    ActionResult,
    ActionStatus,
    ActionType,
    ExecutionReport,
    TaskStatus,
)
from agent.planner import LLMPlanner, QuotaExhaustedError
from tools.open_browser import BrowserSession, open_browser
from tools.screenshot import take_screenshot
from utils.config import get_settings
from utils.logger import get_logger

_LOG = get_logger("agent.browser_agent")


class BrowserAgent:
    """Top-level orchestrator for one autonomous browser task.

    The agent stays alive for a single task (one ``run`` call). Sessions
    are not reused across tasks because Playwright resources are heavy to
    manage and the assignment's scope is single-shot.
    """

    def __init__(self, task: str | None = None) -> None:
        self._settings = get_settings()
        self._memory = AgentMemory(
            task_description=task or self._settings.target_task,
            target_url=self._settings.target_url,
        )
        self._planner = LLMPlanner()
        self._session: BrowserSession | None = None
        self._executor: ActionExecutor | None = None
        self._started_at: datetime = datetime.now()

    # ============================================================ public API
    async def run(self) -> ExecutionReport:
        """Drive the agent loop until the task is finished or steps exhaust.

        Returns the :class:`ExecutionReport` regardless of outcome so the
        caller can serialise it and walk away with a record.

        Note: this method does **not** close the browser. Cleanup is the
        caller's responsibility via :meth:`close` (typically wrapped in a
        ``try/finally``). This separation lets :meth:`wait_for_close` keep
        the window open for the human after the task is logically done.
        """
        self._started_at = datetime.now()
        self._memory.update_status(TaskStatus.IN_PROGRESS)
        _LOG.info("=== WebPilot run started ===")
        _LOG.info("Task: %s", self._memory.task_description)

        try:
            await self._bootstrap()
            await self._main_loop()
        except QuotaExhaustedError as exc:
            # Don't dump a stack trace — the planner already logged the
            # actionable message. Mark failed and produce a report.
            _LOG.error("Aborting run: %s", exc)
            self._memory.update_status(TaskStatus.FAILED)
            await self._final_screenshot()
            return self._build_report(error=str(exc))
        except Exception as exc:  # noqa: BLE001 — top-level safety net
            _LOG.exception("Fatal error during agent run: %s", exc)
            self._memory.update_status(TaskStatus.FAILED)
            await self._final_screenshot()
            return self._build_report(error=str(exc))

        await self._final_screenshot()
        report = self._build_report()
        _LOG.info("=== WebPilot run finished (status=%s) ===", report.status.value)
        return report

    async def wait_for_close(self) -> None:
        """Block until the user closes the Chromium window.

        Only runs when ``BROWSER_KEEP_OPEN_AFTER_RUN`` is true *and* the
        browser is not headless. We poll ``browser.is_connected()`` once
        a second — cheap enough not to matter, simple enough to read.
        """
        if self._session is None or self._settings.browser_headless:
            return
        if not self._settings.browser_keep_open_after_run:
            return

        _LOG.info("-" * 60)
        _LOG.info("Task complete. Browser will stay open.")
        _LOG.info("Close the Chromium window (or press Ctrl-C) to exit.")
        _LOG.info("-" * 60)

        try:
            while self._session.browser.is_connected():
                await asyncio.sleep(1.0)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 — best-effort wait
            _LOG.debug("wait_for_close polling stopped: %s", exc)
        _LOG.info("Browser window closed by user.")

    async def close(self) -> None:
        """Tear down Playwright resources. Safe to call multiple times."""
        if self._session is None:
            return
        await self._session.close()
        self._session = None
        _LOG.info("Browser session released.")

    # ============================================================ lifecycle
    async def _bootstrap(self) -> None:
        """Open the browser, navigate to the target, and prime the executor."""
        self._session, browser_result = await open_browser()
        self._memory.record_action(browser_result)
        self._executor = ActionExecutor(self._session.page, self._memory)

        # Initial screenshot showing the empty browser window.
        empty_shot = await take_screenshot(self._session.page, "browser_opened")
        self._memory.record_action(empty_shot)

        # Navigate to the target URL up-front; the agent loop handles the
        # rest. This is a deterministic bootstrap step — every plan that
        # starts with "open browser then navigate" is equivalent.
        nav_result = await self._executor.execute(
            ActionPlan(
                thought="Bootstrap navigation to the assignment URL.",
                reasoning="Every task starts with the target page loaded.",
                next_action=ActionType.NAVIGATE,
                url=self._memory.target_url,
            )
        )
        self._memory.record_action(nav_result)

        loaded_shot = await take_screenshot(self._session.page, "page_loaded")
        self._memory.record_action(loaded_shot)

    async def _final_screenshot(self) -> None:
        """Capture a final-state screenshot. Best-effort; never raises."""
        if not (self._session and self._executor):
            return
        try:
            final = await take_screenshot(self._session.page, "final_state")
            self._memory.record_action(final)
        except Exception as exc:  # noqa: BLE001
            _LOG.warning("Final screenshot failed: %s", exc)

    # =========================================================== agent loop
    # If the planner emits its "LLM unavailable" fallback this many times
    # in a row, abort the loop — silent looping is worse than a clear error.
    _MAX_CONSECUTIVE_PLAN_FAILURES = 3

    async def _main_loop(self) -> None:
        """Run the Observe → Think → Plan → Act → Verify cycle."""
        assert self._executor is not None  # bootstrapped in _bootstrap

        max_steps = self._settings.agent_max_steps
        consecutive_plan_failures = 0

        for step in range(1, max_steps + 1):
            _LOG.info("--- Step %d / %d ---", step, max_steps)

            # 1. OBSERVE — compact page snapshot for the LLM.
            observation = await self._executor.observe()

            # Short-circuit: if both fields are already filled and verified,
            # we don't need another LLM call. Saves tokens *and* time.
            if self._task_complete(observation):
                _LOG.info("Task already complete — exiting loop early.")
                self._memory.update_status(TaskStatus.SUCCESS)
                return

            # 2. THINK + PLAN — ask the LLM for one next action.
            plan = await self._planner.decide_next_action(self._memory, observation)
            self._memory.add_thought(plan.thought)
            _LOG.info("Thought : %s", plan.thought)
            _LOG.info("Reason  : %s", plan.reasoning)

            # Detect the planner's "LLM unavailable" fallback. After a few
            # in a row, abort — the agent has no path forward.
            if _is_planner_fallback(plan):
                consecutive_plan_failures += 1
                if consecutive_plan_failures >= self._MAX_CONSECUTIVE_PLAN_FAILURES:
                    msg = (
                        f"Aborting after {consecutive_plan_failures} consecutive "
                        f"LLM failures. Last reason: {plan.reasoning}. "
                        "Likely causes: model can't emit valid JSON (try a "
                        "different GROQ_MODEL), invalid API key, or network."
                    )
                    _LOG.error(msg)
                    self._memory.update_status(TaskStatus.FAILED)
                    raise RuntimeError(msg)
            else:
                consecutive_plan_failures = 0

            # 3. ACT — dispatch through the executor.
            result = await self._executor.execute(plan)
            self._memory.record_action(result)

            # 4. VERIFY — track success of target fields, escape on finish.
            self._update_progress_from_result(plan, result)
            if plan.next_action is ActionType.FINISH or result.action is ActionType.FINISH:
                _LOG.info("Planner signalled FINISH.")
                self._finalise_status()
                return

            if result.status is ActionStatus.FAILURE:
                _LOG.warning("Action failed; loop will replan on next step.")

        _LOG.warning("Reached max_steps=%d without explicit FINISH.", max_steps)
        self._finalise_status(default=TaskStatus.PARTIAL)

    # ============================================================ helpers
    def _task_complete(self, observation) -> bool:  # noqa: ANN001 — internal use
        """Heuristic check: have all required inputs been filled and verified?

        For free-form tasks (no ``TARGET_INPUTS``) the agent never short-
        circuits here — completion is decided by the planner emitting
        ``finish``.
        """
        targets = self._settings.target_inputs or {}
        if not targets:
            return False
        if not all(key in self._memory.fields_filled for key in targets):
            return False
        # Verify against the most recent successful VERIFY action's data.
        for action in reversed(self._memory.action_history):
            if action.action is ActionType.VERIFY and action.succeeded:
                for key, expected in targets.items():
                    actual = (action.data.get(f"{key}_value") or "")
                    if actual.strip() != expected.strip():
                        return False
                return True
        return False

    def _update_progress_from_result(
        self, plan: ActionPlan, result: ActionResult
    ) -> None:
        """Record field-fill events derived from the planner intent + result.

        We match the typed text back to a ``TARGET_INPUTS`` value so the
        memory tracks which logical field was just filled, regardless of
        what selector the planner used.
        """
        if result.action is not ActionType.SEND_KEYS or not result.succeeded:
            return
        text = (plan.text_value or "").strip()
        for key, value in (self._settings.target_inputs or {}).items():
            if text == value.strip():
                self._memory.mark_field_filled(key, text)
                return

    def _finalise_status(self, default: TaskStatus = TaskStatus.SUCCESS) -> None:
        """Pick the right final status based on field-fill coverage.

        Free-form tasks (no ``TARGET_INPUTS``) end with whichever default
        is passed in — usually ``SUCCESS`` when the planner emitted
        ``finish`` and ``PARTIAL`` when the loop hit max_steps.
        """
        targets = self._settings.target_inputs or {}
        if not targets:
            self._memory.update_status(default)
            return

        filled = sum(1 for key in targets if self._memory.fields_filled.get(key))
        total = len(targets)
        if filled == total:
            self._memory.update_status(TaskStatus.SUCCESS)
        elif filled > 0:
            self._memory.update_status(TaskStatus.PARTIAL)
        else:
            self._memory.update_status(default)

    def _build_report(self, error: str | None = None) -> ExecutionReport:
        """Assemble the final :class:`ExecutionReport` from memory state."""
        finished = datetime.now()
        return ExecutionReport(
            status=self._memory.task_status,
            task=self._memory.task_description,
            url=self._memory.current_url or self._memory.target_url,
            execution_time_seconds=(finished - self._started_at).total_seconds(),
            started_at=self._started_at,
            finished_at=finished,
            steps=self._memory.total_steps,
            actions=list(self._memory.action_history),
            screenshots=list(self._memory.screenshots),
            fields_filled=self._memory.fields_filled,
            error=error,
            thoughts=list(self._memory.thoughts),
        )

    def write_report(self, report: ExecutionReport) -> Path:
        """Serialise the report to JSON and return the on-disk path."""
        target: Path = self._settings.report_path
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = report.model_dump(mode="json")
        payload["llm_usage"] = self._planner.total_usage
        with target.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, default=str)
        _LOG.info("Report written to %s", target)
        return target


# Module-level helpers --------------------------------------------------------
_PLANNER_FALLBACK_THOUGHT = "LLM unavailable — re-observe and retry."


def _is_planner_fallback(plan: ActionPlan) -> bool:
    """True when the planner returned its deterministic LLM-failure fallback.

    This shape is emitted by :meth:`LLMPlanner._fallback_plan` whenever the
    upstream call errors out or the response can't be parsed. Catching it
    here lets the agent loop bail out instead of spinning silently.
    """
    return plan.thought == _PLANNER_FALLBACK_THOUGHT

