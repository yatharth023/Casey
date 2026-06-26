"""Launch a Playwright Chromium browser configured for the agent.

The tool returns the live :class:`BrowserAgentContext` (browser + context +
page) so the rest of the agent can drive it. We deliberately keep this in
a single tool file — opening the browser is a one-shot per session.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from playwright.async_api import (
    Browser,
    BrowserContext,
    Page,
    Playwright,
    async_playwright,
)

from agent.models import ActionResult, ActionStatus, ActionType
from utils.config import get_settings
from utils.logger import get_logger

_LOG = get_logger("tools.open_browser")


@dataclass
class BrowserSession:
    """Bundle of live Playwright handles owned by the agent.

    Kept as a dataclass (not Pydantic) because Playwright handles aren't
    serialisable and we never persist this object.
    """

    playwright: Playwright
    browser: Browser
    context: BrowserContext
    page: Page

    async def close(self) -> None:
        """Tear down browser + Playwright cleanly. Safe to call twice."""
        try:
            await self.context.close()
        except Exception:  # noqa: BLE001 — best-effort cleanup
            pass
        try:
            await self.browser.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            await self.playwright.stop()
        except Exception:  # noqa: BLE001
            pass


async def open_browser() -> tuple[BrowserSession, ActionResult]:
    """Spin up Chromium and return both the session and an action result.

    Returns:
        Tuple of (session, action_result). The session is None-equivalent
        if the action failed — callers must check ``action_result.status``.
    """
    settings = get_settings()
    started_at = datetime.now()
    _LOG.info("Launching Chromium (headless=%s)", settings.browser_headless)

    try:
        playwright = await async_playwright().start()
        browser = await playwright.chromium.launch(
            headless=settings.browser_headless,
            slow_mo=settings.browser_slow_mo_ms,
            args=["--start-maximized", "--disable-blink-features=AutomationControlled"],
        )
        context = await browser.new_context(
            viewport={
                "width": settings.browser_viewport_width,
                "height": settings.browser_viewport_height,
            },
            user_agent=(
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36 WebPilot/1.0"
            ),
        )
        context.set_default_timeout(settings.page_timeout_ms)
        page = await context.new_page()

        session = BrowserSession(playwright, browser, context, page)
        _LOG.info("Browser launched successfully")
        return session, ActionResult(
            action=ActionType.OPEN_BROWSER,
            status=ActionStatus.SUCCESS,
            message="Chromium browser launched.",
            started_at=started_at,
            finished_at=datetime.now(),
            data={"headless": settings.browser_headless},
        )
    except Exception as exc:  # noqa: BLE001
        _LOG.error("Failed to launch browser: %s", exc)
        # Synthesise an empty session-like return to keep typing simple;
        # callers must inspect the result before using the session.
        raise RuntimeError(f"open_browser failed: {exc}") from exc
