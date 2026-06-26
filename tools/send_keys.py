"""Type text into a specific input/textarea, verifying the value afterwards."""

from __future__ import annotations

import asyncio
from datetime import datetime

from playwright.async_api import Page, TimeoutError as PWTimeout

from agent.models import ActionResult, ActionStatus, ActionType
from utils.config import get_settings
from utils.helpers import truncate
from utils.logger import get_logger

_LOG = get_logger("tools.send_keys")


async def send_keys(page: Page, selector: str, text: str, verify: bool = True) -> ActionResult:
    """Focus ``selector``, clear it, then type ``text``.

    The function explicitly verifies the value the field ends up with so
    upstream code can react to silent failures (e.g. controlled React
    components rejecting the typed input).
    """
    settings = get_settings()
    started_at = datetime.now()
    attempts = settings.agent_retry_attempts
    last_error: str = ""

    for attempt in range(1, attempts + 1):
        _LOG.info(
            "send_keys → %s = '%s' (attempt %d/%d)",
            selector,
            truncate(text, 60),
            attempt,
            attempts,
        )
        try:
            locator = page.locator(selector).first
            await locator.wait_for(state="visible", timeout=settings.page_timeout_ms)
            await locator.scroll_into_view_if_needed()
            await locator.click()
            # Clear with select-all/delete for robustness across React inputs.
            await locator.press("ControlOrMeta+a")
            await locator.press("Delete")
            await locator.type(text, delay=20)

            if not verify:
                return _result_success(selector, text, started_at, verified=False)

            actual = await _read_value(page, selector)
            if actual is not None and actual.strip() == text.strip():
                _LOG.info("Verified value for %s", selector)
                return _result_success(selector, text, started_at, verified=True)

            last_error = (
                f"Verification mismatch: expected '{truncate(text, 50)}', "
                f"got '{truncate(actual or '', 50)}'"
            )
            _LOG.warning(last_error)
        except PWTimeout as exc:
            last_error = f"Element not visible within timeout: {exc}"
            _LOG.warning(last_error)
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
            _LOG.warning("send_keys error on %s: %s", selector, last_error)

        if attempt < attempts:
            delay = settings.agent_retry_base_delay * (2 ** (attempt - 1))
            await asyncio.sleep(delay)

    _LOG.error("send_keys failed for %s: %s", selector, last_error)
    return ActionResult(
        action=ActionType.SEND_KEYS,
        status=ActionStatus.FAILURE,
        message=f"send_keys failed on {selector}: {last_error}",
        data={"selector": selector, "text": text},
        started_at=started_at,
        finished_at=datetime.now(),
    )


def _result_success(
    selector: str,
    text: str,
    started_at: datetime,
    *,
    verified: bool,
) -> ActionResult:
    """Internal: build a success result for both verified/unverified paths."""
    return ActionResult(
        action=ActionType.SEND_KEYS,
        status=ActionStatus.SUCCESS,
        message=f"Typed text into {selector}",
        data={"selector": selector, "text": text, "verified": verified},
        started_at=started_at,
        finished_at=datetime.now(),
    )


async def _read_value(page: Page, selector: str) -> str | None:
    """Read the current value of an input/textarea via JS — works regardless
    of whether React controls the component."""
    try:
        return await page.eval_on_selector(
            selector,
            "el => 'value' in el ? el.value : el.textContent",
        )
    except Exception:  # noqa: BLE001 — verification is best-effort
        return None
