"""Click an element identified by a Playwright selector.

Distinct from :mod:`tools.click` (which clicks at pixel coordinates) and
:mod:`tools.double_click` (which double-clicks). This is the "regular"
click most plans want: "click the video thumbnail" — by selector, with
visibility + scroll-into-view + wait baked in.
"""

from __future__ import annotations

from datetime import datetime

from playwright.async_api import Page, TimeoutError as PWTimeout

from agent.models import ActionResult, ActionStatus, ActionType
from utils.config import get_settings
from utils.logger import get_logger

_LOG = get_logger("tools.click_element")


async def click_element(page: Page, selector: str) -> ActionResult:
    """Locate ``selector`` and single-click it once it is visible."""
    settings = get_settings()
    started_at = datetime.now()
    _LOG.info("Clicking %s", selector)

    if not selector:
        return ActionResult(
            action=ActionType.CLICK_ELEMENT,
            status=ActionStatus.FAILURE,
            message="click_element requires a selector.",
            started_at=started_at,
            finished_at=datetime.now(),
        )

    try:
        locator = page.locator(selector).first
        await locator.wait_for(state="visible", timeout=settings.page_timeout_ms)
        await locator.scroll_into_view_if_needed()
        await locator.click()
        return ActionResult(
            action=ActionType.CLICK_ELEMENT,
            status=ActionStatus.SUCCESS,
            message=f"Clicked {selector}",
            data={"selector": selector},
            started_at=started_at,
            finished_at=datetime.now(),
        )
    except PWTimeout as exc:
        _LOG.error("click_element timeout on %s: %s", selector, exc)
        return ActionResult(
            action=ActionType.CLICK_ELEMENT,
            status=ActionStatus.FAILURE,
            message=f"Timed out waiting for {selector}: {exc}",
            started_at=started_at,
            finished_at=datetime.now(),
        )
    except Exception as exc:  # noqa: BLE001
        _LOG.error("click_element failed on %s: %s", selector, exc)
        return ActionResult(
            action=ActionType.CLICK_ELEMENT,
            status=ActionStatus.FAILURE,
            message=f"click_element failed on {selector}: {exc}",
            started_at=started_at,
            finished_at=datetime.now(),
        )
