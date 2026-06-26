"""Scroll the page up or down by a pixel amount."""

from __future__ import annotations

from datetime import datetime

from playwright.async_api import Page

from agent.models import ActionResult, ActionStatus, ActionType
from utils.logger import get_logger

_LOG = get_logger("tools.scroll")

_DEFAULT_AMOUNT = 600
_VALID_DIRECTIONS = {"up", "down"}


async def scroll(page: Page, direction: str = "down", amount: int = _DEFAULT_AMOUNT) -> ActionResult:
    """Scroll the page vertically.

    Args:
        page:      Playwright page to scroll.
        direction: ``"up"`` or ``"down"``.
        amount:    Pixels to scroll (positive integer).
    """
    started_at = datetime.now()
    direction = (direction or "down").lower()
    amount = abs(amount or _DEFAULT_AMOUNT)

    if direction not in _VALID_DIRECTIONS:
        msg = f"Invalid scroll direction '{direction}', must be one of {_VALID_DIRECTIONS}"
        _LOG.error(msg)
        return ActionResult(
            action=ActionType.SCROLL,
            status=ActionStatus.FAILURE,
            message=msg,
            started_at=started_at,
            finished_at=datetime.now(),
        )

    delta = amount if direction == "down" else -amount
    _LOG.info("Scrolling %s by %d px", direction, amount)

    try:
        await page.mouse.wheel(0, delta)
        return ActionResult(
            action=ActionType.SCROLL,
            status=ActionStatus.SUCCESS,
            message=f"Scrolled {direction} {amount}px",
            data={"direction": direction, "amount": amount},
            started_at=started_at,
            finished_at=datetime.now(),
        )
    except Exception as exc:  # noqa: BLE001
        _LOG.error("Scroll failed: %s", exc)
        return ActionResult(
            action=ActionType.SCROLL,
            status=ActionStatus.FAILURE,
            message=f"Scroll failed: {exc}",
            started_at=started_at,
            finished_at=datetime.now(),
        )
