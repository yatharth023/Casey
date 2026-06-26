"""Mouse click at absolute page coordinates."""

from __future__ import annotations

from datetime import datetime

from playwright.async_api import Page

from agent.models import ActionResult, ActionStatus, ActionType
from utils.logger import get_logger

_LOG = get_logger("tools.click")


async def click_on_screen(page: Page, x: int, y: int) -> ActionResult:
    """Perform a left mouse click at the given page coordinates.

    Useful when no good selector exists but the planner has a screenshot
    and can point at a pixel location.
    """
    started_at = datetime.now()
    _LOG.info("Click at (%d, %d)", x, y)

    try:
        await page.mouse.click(x, y)
        return ActionResult(
            action=ActionType.CLICK,
            status=ActionStatus.SUCCESS,
            message=f"Clicked at ({x}, {y})",
            data={"x": x, "y": y},
            started_at=started_at,
            finished_at=datetime.now(),
        )
    except Exception as exc:  # noqa: BLE001
        _LOG.error("Click failed at (%d, %d): %s", x, y, exc)
        return ActionResult(
            action=ActionType.CLICK,
            status=ActionStatus.FAILURE,
            message=f"Click at ({x}, {y}) failed: {exc}",
            started_at=started_at,
            finished_at=datetime.now(),
        )
