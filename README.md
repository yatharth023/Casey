# WebPilot AI Agent

A production-quality, GenAI-powered website automation agent.
Built with **Python 3.12**, **Playwright**, and **Groq** (via the
OpenAI-compatible chat API, driven by the `openai` SDK).

WebPilot is *not* a hardcoded automation script. It is an autonomous
agent that **observes → thinks → plans → acts → verifies** through a
modular tool layer, using `llama-3.3-70b-versatile` (on Groq) for
reasoning at each step. The planner is provider-agnostic — point
`GROQ_BASE_URL` at any OpenAI-compatible endpoint (OpenAI, OpenRouter,
Together, etc.) and it just works.

---

## Project Overview

The agent autonomously performs this task end-to-end:

1. Launches a Chromium browser.
2. Navigates to <https://ui.shadcn.com/docs/forms/react-hook-form>.
3. Analyses the live DOM and produces a compact page observation.
4. Asks the LLM planner (Groq) what to do next (JSON output).
5. Detects the **Name** and **Description** form fields using a
   six-strategy fallback chain (exact selector → label → placeholder →
   ARIA → DOM analysis → LLM-assisted reasoning).
6. Fills the fields with the configured values.
7. Verifies the values by reading them back from the DOM.
8. Captures screenshots at every important stage.
9. Writes a structured `report.json` describing the entire run.

The implementation is a miniature, viva-explainable analogue of tools
like *Browser Use*, *OpenAI Agents SDK*, or *AutoGPT* — adapted to the
browser-automation domain.

---

## Features

- **True agent loop** — Observe → Think → Plan → Act → Verify, repeated
  until the task is finished (or `AGENT_MAX_STEPS` is reached).
- **Modular tool layer** — one file per browser action; tools never
  contain business logic.
- **JSON-mode structured outputs** — the planner uses Groq's
  `response_format={"type": "json_object"}` and validates with Pydantic,
  so no fragile string parsing.
- **Intelligent element detection** — six-strategy fallback chain that
  starts cheap and offline, escalates to LLM reasoning only if needed.
- **Memory layer** — every URL, action, screenshot, element, and thought
  is persisted in a typed `AgentMemory` object during execution.
- **Verification layer** — typed values are read back from the DOM
  before the agent considers a field "filled".
- **Robust error handling** — retries with exponential backoff (1s, 2s,
  4s), graceful tool failures (no silent crashes).
- **Production logging** — colour-coded console + rotating file logs
  in `logs/agent.log`.
- **Structured execution report** — `report.json` with status, actions,
  screenshots, fields filled, and LLM token usage.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      BrowserAgent                           │
│  (orchestrates the Observe → Think → Plan → Act → Verify    │
│   loop and owns the browser session)                        │
└──────┬──────────────┬──────────────┬──────────────┬─────────┘
       │              │              │              │
       ▼              ▼              ▼              ▼
   AgentMemory   LLMPlanner   ActionExecutor   BrowserSession
   (typed state) (Groq LLM)  (dispatch + DOM)  (Playwright)
                                   │
                                   ▼
                       ┌───── Tool Layer ─────┐
                       │ open_browser         │
                       │ navigate_to_url      │
                       │ take_screenshot      │
                       │ click_on_screen      │
                       │ send_keys            │
                       │ scroll               │
                       │ double_click         │
                       └──────────────────────┘
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for component diagrams (Mermaid),
flow charts, and error-recovery strategy.

---

## Installation

### 1. Clone & enter the project

```bash
cd website-automation-agent
```

### 2. Create a virtual environment (Python 3.12+)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Install the Playwright browsers

```bash
playwright install chromium
```

### 5. Configure environment variables

```bash
cp .env.example .env
# Open .env and set GROQ_API_KEY=<your-real-key>
```

---

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `GROQ_API_KEY` | _(required)_ | Groq API key used by the planner. |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Reasoning model. |
| `GROQ_BASE_URL` | `https://api.groq.com/openai/v1` | OpenAI-compatible endpoint. Swap to use a different provider. |
| `GROQ_TEMPERATURE` | `0.1` | Low so decisions stay deterministic. |
| `GROQ_MAX_TOKENS` | `1024` | Cap planner responses. |
| `TARGET_URL` | shadcn form URL | Page the agent will drive. |
| `TARGET_TASK` | _(shadcn form-fill description)_ | Free-form task description handed to the planner. Change this to ask the agent to do anything else. |
| `TARGET_INPUTS` | _(JSON: name + description)_ | JSON map of logical field name → value to type. Keys double as hint keywords for the offline fallback detector. Set to `{}` for free-form tasks (e.g. search, click). |
| `BROWSER_HEADLESS` | `false` | Show the browser for the viva demo. |
| `BROWSER_SLOW_MO_MS` | `50` | Slow Playwright down so a human can watch. |
| `BROWSER_VIEWPORT_WIDTH` | `1440` | Viewport width. |
| `BROWSER_VIEWPORT_HEIGHT` | `900` | Viewport height. |
| `PAGE_TIMEOUT_MS` | `30000` | Default page operation timeout. |
| `BROWSER_KEEP_OPEN_AFTER_RUN` | `true` | Leave Chromium open after the task finishes; script exits when you close the window. Set to `false` for auto-close. |
| `AGENT_MAX_STEPS` | `20` | Loop safety cap. |
| `AGENT_RETRY_ATTEMPTS` | `3` | Per-action retry budget. |
| `AGENT_RETRY_BASE_DELAY` | `1.0` | Base seconds for exponential backoff. |
| `LOG_LEVEL` | `INFO` | `DEBUG`/`INFO`/`WARNING`/`ERROR`. |
| `LOG_DIR` | `logs` | Where `agent.log` is written. |
| `SCREENSHOTS_DIR` | `screenshots` | Where PNGs land. |
| `REPORT_PATH` | `report.json` | Final report file. |

---

## Running the Project

```bash
python main.py
```

### Running a different task

The agent is generic. Edit `.env` and change three values:

```
TARGET_URL=https://www.youtube.com
TARGET_TASK=Use the search bar to search for "lofi hip hop" and submit.
TARGET_INPUTS={"search": "lofi hip hop"}
```

Logical keys in `TARGET_INPUTS` (`search`, `name`, `email`, `query`,
…) double as hints for the offline fallback detector — pick names
that resemble the labels / placeholders on the target page so the
heuristic detector has a chance if the LLM's selector misses.

For tasks that don't fill forms (a click flow, a navigation chain),
set `TARGET_INPUTS={}` — the planner will reason purely from the
task description and live page observation.

What you will see:

1. A Chromium window launches.
2. The agent navigates to the shadcn form page.
3. A snapshot of detected inputs / textareas / buttons is logged.
4. The planner emits structured JSON for each step (thought, reasoning,
   next action).
5. The Name and Description fields fill in, character by character.
6. Verification reads the values back and the loop ends with `finish`.
7. The browser closes and `report.json` is written.

### Sample console excerpt

```
[14:23:01] INFO  webpilot.main: Target URL: https://ui.shadcn.com/docs/forms/react-hook-form
[14:23:02] INFO  webpilot.tools.open_browser: Launching Chromium (headless=False)
[14:23:04] INFO  webpilot.tools.navigate: Navigating to https://ui.shadcn.com/...
[14:23:06] INFO  webpilot.agent.browser_agent: --- Step 1 / 20 ---
[14:23:06] INFO  webpilot.agent.planner: Planner: asking llama-3.3-70b-versatile for next action
[14:23:08] INFO  webpilot.agent.planner: Planner decided: send_keys — Type the configured name into the Name input.
[14:23:08] INFO  webpilot.tools.send_keys: send_keys → input[name="username"] = 'John Doe'
[14:23:09] INFO  webpilot.tools.send_keys: Verified value for input[name="username"]
[14:23:09] INFO  webpilot.agent.memory: Memory: field 'name' filled.
...
[14:23:18] INFO  webpilot.agent.browser_agent: === WebPilot run finished (status=success) ===
```

### Sample `report.json` (truncated)

```json
{
  "status": "success",
  "task": "Open a browser, navigate to the shadcn ... generate an execution report.",
  "url": "https://ui.shadcn.com/docs/forms/react-hook-form",
  "execution_time_seconds": 17.3,
  "steps": 8,
  "fields_filled": {
    "name": "John Doe",
    "description": "AI-powered browser automation agent built using Playwright and OpenAI."
  },
  "screenshots": [
    "screenshots/20260624_142301_browser_opened.png",
    "screenshots/20260624_142304_page_loaded.png",
    "screenshots/20260624_142312_form_filled.png",
    "screenshots/20260624_142318_final_state.png"
  ],
  "llm_usage": { "prompt_tokens": 2104, "completion_tokens": 412 }
}
```

---

## Screenshots

PNGs land in `screenshots/` with timestamped filenames:

```
screenshots/
├── 20260624_142301_browser_opened.png
├── 20260624_142304_page_loaded.png
├── 20260624_142312_form_filled.png
└── 20260624_142318_final_state.png
```

These are saved automatically at every important stage and listed in
the final `report.json`.

---

## Project Structure

```
website-automation-agent/
├── agent/
│   ├── browser_agent.py     # Top-level Observe→Think→Plan→Act→Verify loop
│   ├── planner.py           # Groq planner (OpenAI-compatible) with JSON output
│   ├── executor.py          # Dispatcher + intelligent element detector
│   ├── memory.py            # Typed in-process memory
│   └── models.py            # Pydantic models for the whole agent
├── tools/
│   ├── open_browser.py
│   ├── navigate.py
│   ├── screenshot.py
│   ├── click.py
│   ├── send_keys.py
│   ├── scroll.py
│   └── double_click.py
├── utils/
│   ├── config.py            # pydantic-settings + .env loader
│   ├── logger.py            # Console + rotating file logging
│   └── helpers.py
├── screenshots/             # PNG artefacts
├── logs/                    # agent.log
├── main.py                  # Entry point
├── requirements.txt
├── .env.example
├── README.md
└── ARCHITECTURE.md
```

---

## Future Enhancements

- **Vision-language planning** — route screenshots to a multimodal model
  (OpenAI gpt-4o, Llama 4 Scout on Groq) when the DOM probe is
  insufficient (e.g. canvas-rendered UIs).
- **Multi-task framework** — generalise the task description so the
  same agent can solve forms across arbitrary sites.
- **Self-correction loop** — if a selector misses, ask the LLM to
  re-derive one from the latest observation rather than failing.
- **Headless CI run** — wire the agent into GitHub Actions for nightly
  regression of the shadcn form smoke test.
- **Cost dashboard** — chart token usage and per-action latency.
- **Persisted memory** — write `AgentMemory` to disk for long-running
  multi-session tasks.

---

## Acknowledgements

Built as a university GenAI assignment to demonstrate agentic AI
concepts — *tool calling, planning, reasoning, memory, verification* —
on top of real browser automation.
