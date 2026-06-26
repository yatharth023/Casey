"""Double-click a specific element by selector."""

from __future__ import annotations

from datetime import datetime

from playwright.async_api import Page, TimeoutError as PWTimeout

from agent.models import ActionResult, ActionStatus, ActionType
from utils.config import get_settings
from utils.logger import get_logger

_LOG = get_logger("tools.double_click")


async def double_click(page: Page, selector: str) -> ActionResult:
    """Locate ``selector`` and double-click it once visible."""
    settings = get_settings()
    started_at = datetime.now()
    _LOG.info("Double-clicking %s", selector)

    try:
        locator = page.locator(selector).first
        await locator.wait_for(state="visible", timeout=settings.page_timeout_ms)
        await locator.scroll_into_view_if_needed()
        await locator.dblclick()
        return ActionResult(
            action=ActionType.DOUBLE_CLICK,
            status=ActionStatus.SUCCESS,
            message=f"Double-clicked {selector}",
            data={"selector": selector},
            started_at=started_at,
            finished_at=datetime.now(),
        )
    except PWTimeout as exc:
        _LOG.error("double_click timeout on %s: %s", selector, exc)
        return ActionResult(
            action=ActionType.DOUBLE_CLICK,
            status=ActionStatus.FAILURE,
            message=f"Timed out waiting for {selector}: {exc}",
            started_at=started_at,
            finished_at=datetime.now(),
        )
    except Exception as exc:  # noqa: BLE001
        _LOG.error("double_click failed on %s: %s", selector, exc)
        return ActionResult(
            action=ActionType.DOUBLE_CLICK,
            status=ActionStatus.FAILURE,
            message=f"double_click failed on {selector}: {exc}",
            started_at=started_at,
            finished_at=datetime.now(),
        )
