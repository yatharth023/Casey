"""Save a PNG screenshot of the current page."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from playwright.async_api import Page

from agent.models import ActionResult, ActionStatus, ActionType
from utils.config import get_settings
from utils.helpers import slugify, timestamp_now
from utils.logger import get_logger

_LOG = get_logger("tools.screenshot")


async def take_screenshot(page: Page, name: str, full_page: bool = True) -> ActionResult:
    """Capture a screenshot and return the saved file path on success.

    Filenames follow the project convention ``YYYYMMDD_HHMMSS_<slug>.png``
    so screenshots sort naturally by capture time.
    """
    settings = get_settings()
    started_at = datetime.now()

    safe_name = slugify(name)
    filename = f"{timestamp_now()}_{safe_name}.png"
    target: Path = settings.screenshots_dir / filename

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        await page.screenshot(path=str(target), full_page=full_page)
        _LOG.info("Screenshot saved: %s", target)
        return ActionResult(
            action=ActionType.SCREENSHOT,
            status=ActionStatus.SUCCESS,
            message=f"Screenshot saved to {target}",
            screenshot_path=str(target),
            data={"name": name, "full_page": full_page},
            started_at=started_at,
            finished_at=datetime.now(),
        )
    except Exception as exc:  # noqa: BLE001
        _LOG.error("Screenshot failed (%s): %s", name, exc)
        return ActionResult(
            action=ActionType.SCREENSHOT,
            status=ActionStatus.FAILURE,
            message=f"Screenshot '{name}' failed: {exc}",
            started_at=started_at,
            finished_at=datetime.now(),
        )
