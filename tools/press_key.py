"""Press a keyboard key.

Distinct from :mod:`tools.send_keys` because we want to *submit* a form
without first clearing its contents. ``send_keys`` is designed for filling
inputs — it focuses, selects-all, deletes, then types. That behaviour is
wrong when the next step is "press Enter to submit the search".
"""

from __future__ import annotations

from datetime import datetime

from playwright.async_api import Page, TimeoutError as PWTimeout

from agent.models import ActionResult, ActionStatus, ActionType
from utils.config import get_settings
from utils.logger import get_logger

_LOG = get_logger("tools.press_key")


async def press_key(page: Page, key: str, selector: str | None = None) -> ActionResult:
    """Press ``key`` on the page or, optionally, on a focused element.

    Args:
        page:     Playwright page.
        key:      Playwright key name — e.g. ``"Enter"``, ``"Tab"``,
                  ``"Escape"``, ``"ArrowDown"``. Case-sensitive.
        selector: When provided, the element matched by this selector is
                  focused (clicked) before the key is pressed. Useful for
                  "press Enter on the search input".

    Notes:
        We never clear the element's value first — pressing Enter on a
        partially-filled field should keep the field's content.
    """
    settings = get_settings()
    started_at = datetime.now()

    if not key:
        return ActionResult(
            action=ActionType.PRESS_KEY,
            status=ActionStatus.FAILURE,
            message="press_key requires a key name (e.g. 'Enter').",
            started_at=started_at,
            finished_at=datetime.now(),
        )

    _LOG.info("press_key key=%s selector=%s", key, selector)
    try:
        if selector:
            locator = page.locator(selector).first
            await locator.wait_for(state="visible", timeout=settings.page_timeout_ms)
            await locator.scroll_into_view_if_needed()
            # Pressing on the locator focuses + presses in one step. This
            # avoids the click-to-focus race that bare keyboard.press has.
            await locator.press(key)
        else:
            await page.keyboard.press(key)

        return ActionResult(
            action=ActionType.PRESS_KEY,
            status=ActionStatus.SUCCESS,
            message=f"Pressed {key}" + (f" on {selector}" if selector else ""),
            data={"key": key, "selector": selector},
            started_at=started_at,
            finished_at=datetime.now(),
        )
    except PWTimeout as exc:
        _LOG.error("press_key timeout on %s: %s", selector, exc)
        return ActionResult(
            action=ActionType.PRESS_KEY,
            status=ActionStatus.FAILURE,
            message=f"Timed out waiting for {selector}: {exc}",
            started_at=started_at,
            finished_at=datetime.now(),
        )
    except Exception as exc:  # noqa: BLE001
        _LOG.error("press_key failed (key=%s): %s", key, exc)
        return ActionResult(
            action=ActionType.PRESS_KEY,
            status=ActionStatus.FAILURE,
            message=f"press_key '{key}' failed: {exc}",
            started_at=started_at,
            finished_at=datetime.now(),
        )
