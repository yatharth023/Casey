"""Navigate the Playwright page to a URL with retries and verification."""

from __future__ import annotations

import asyncio
from datetime import datetime

from playwright.async_api import Page, TimeoutError as PWTimeout

from agent.models import ActionResult, ActionStatus, ActionType
from utils.config import get_settings
from utils.logger import get_logger

_LOG = get_logger("tools.navigate")


async def navigate_to_url(page: Page, url: str) -> ActionResult:
    """Navigate ``page`` to ``url`` with retry + exponential backoff.

    On success the URL is verified by reading ``page.url`` back. We wait for
    the ``networkidle`` lifecycle event so dynamic frameworks (Next.js,
    React) have a chance to mount client-only components — important for
    the shadcn demo which is heavily client-rendered.

    The URL is normalized to add ``https://`` if no scheme is present,
    so an LLM-emitted bare hostname does not blow up navigation.
    """
    settings = get_settings()
    started_at = datetime.now()
    attempts = settings.agent_retry_attempts
    last_error: str = ""

    url = (url or "").strip()
    if url and "://" not in url:
        url = f"https://{url}"
        _LOG.info("Normalised URL to %s", url)

    for attempt in range(1, attempts + 1):
        _LOG.info("Navigating to %s (attempt %d/%d)", url, attempt, attempts)
        try:
            await page.goto(url, wait_until="domcontentloaded", timeout=settings.page_timeout_ms)
            try:
                await page.wait_for_load_state("networkidle", timeout=settings.page_timeout_ms)
            except PWTimeout:
                # Some sites never reach networkidle; that's OK, the DOM is loaded.
                _LOG.warning("networkidle timeout — continuing with DOM-loaded state")

            final_url = page.url
            _LOG.info("Navigation complete: %s", final_url)
            return ActionResult(
                action=ActionType.NAVIGATE,
                status=ActionStatus.SUCCESS,
                message=f"Navigated to {final_url}",
                data={"requested_url": url, "final_url": final_url},
                started_at=started_at,
                finished_at=datetime.now(),
            )
        except PWTimeout as exc:
            last_error = f"Timeout after {settings.page_timeout_ms}ms: {exc}"
            _LOG.warning("Navigation timeout: %s", last_error)
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
            _LOG.warning("Navigation failed: %s", last_error)

        if attempt < attempts:
            delay = settings.agent_retry_base_delay * (2 ** (attempt - 1))
            _LOG.warning("Retrying navigation in %.1fs", delay)
            await asyncio.sleep(delay)

    _LOG.error("Navigation failed after %d attempts: %s", attempts, last_error)
    return ActionResult(
        action=ActionType.NAVIGATE,
        status=ActionStatus.FAILURE,
        message=f"Failed to navigate to {url}: {last_error}",
        data={"requested_url": url, "attempts": attempts},
        started_at=started_at,
        finished_at=datetime.now(),
    )
