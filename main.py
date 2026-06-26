"""WebPilot AI Agent — command-line entry point.

Run with:

    python main.py

Configuration is loaded from the ``.env`` file (see ``.env.example``). The
agent will open a Chromium browser, navigate to the configured target URL,
fill the Name and Description fields, take screenshots, and write
``report.json`` describing the run.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

# Make local imports work no matter where the user invokes the script from.
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.browser_agent import BrowserAgent  # noqa: E402 — after sys.path tweak
from agent.models import TaskStatus  # noqa: E402
from utils.config import get_settings  # noqa: E402
from utils.logger import get_logger, setup_logging  # noqa: E402


async def _run() -> int:
    """Drive a single agent run and return a POSIX-style exit code."""
    setup_logging()
    log = get_logger("main")
    settings = get_settings()

    if not settings.groq_api_key:
        log.error(
            "GROQ_API_KEY is not set. Copy .env.example to .env and "
            "fill in your key before running the agent."
        )
        return 2

    log.info("Target URL : %s", settings.target_url)
    log.info("Task        : %s", settings.target_task)
    if settings.target_inputs:
        log.info("Inputs to fill:")
        for key, value in settings.target_inputs.items():
            display = value if len(value) <= 80 else value[:77] + "…"
            log.info("  %s = %r", key, display)
    else:
        log.info("Inputs to fill: (none — free-form task)")

    agent = BrowserAgent()
    try:
        report = await agent.run()
        report_path = agent.write_report(report)

        log.info("Run complete. Status=%s", report.status.value)
        log.info("Report at: %s", report_path)
        log.info("Screenshots:")
        for shot in report.screenshots:
            log.info("  • %s", shot)

        # If configured, leave the browser open for inspection. This blocks
        # until the user closes the Chromium window (or Ctrl-C is hit).
        await agent.wait_for_close()
    finally:
        # Always release Playwright resources, even on Ctrl-C / errors.
        await agent.close()

    return 0 if report.status is TaskStatus.SUCCESS else 1


def main() -> None:
    """Synchronous wrapper so ``python main.py`` Just Works."""
    try:
        exit_code = asyncio.run(_run())
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        exit_code = 130
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
