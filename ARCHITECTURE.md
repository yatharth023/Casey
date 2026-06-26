# ARCHITECTURE — WebPilot AI Agent

This document explains how WebPilot is structured, how data flows through
its layers, and how it recovers from real-world browser failures.

It is intended as a viva-friendly companion to [README.md](README.md).

---

## 1. System Overview

WebPilot is an **autonomous browser-automation agent**. It combines a
Large Language Model (LLM) for *reasoning + planning* with a Playwright
browser for *acting*, all glued together by a structured agent loop.

```mermaid
flowchart LR
    User([User]) --> Main[main.py]
    Main --> Agent[BrowserAgent]

    Agent --> Memory[(AgentMemory)]
    Agent --> Planner[LLMPlanner<br/>Groq llama-3.3-70b]
    Agent --> Executor[ActionExecutor]
    Executor --> Tools{{Tool Layer}}
    Tools --> Browser[Playwright Chromium]
    Browser --> WebPage[(Target webpage)]

    classDef agent fill:#1f77b4,stroke:#08456f,color:#fff;
    classDef tools fill:#2ca02c,stroke:#1d691d,color:#fff;
    classDef store fill:#ff7f0e,stroke:#aa520a,color:#fff;
    class Agent,Planner,Executor agent;
    class Tools,Browser tools;
    class Memory store;
```

The three loud separations of concern are deliberate:

| Concern | Owner | Why isolated |
| --- | --- | --- |
| *What* to do next | `LLMPlanner` | Only one component talks to the LLM. |
| *How* to do it | `ActionExecutor` + tools | Tools have no business logic. |
| *What we know* | `AgentMemory` | Pure state, no behaviour. |

---

## 2. Component Responsibilities

### `main.py`
- Loads `.env` via `pydantic-settings`.
- Initialises logging.
- Instantiates `BrowserAgent` and awaits `agent.run()`.
- Writes `report.json` and exits with a status code.

### `agent/browser_agent.py` — `BrowserAgent`
- Owns the Playwright `BrowserSession`.
- Bootstraps the run (open browser → screenshot → navigate → screenshot).
- Drives the **Observe → Think → Plan → Act → Verify** loop.
- Maintains task-status transitions (`pending` → `in_progress` →
  `success` / `partial` / `failed`).
- Builds and serialises the final `ExecutionReport`.

### `agent/planner.py` — `LLMPlanner`
- The only component that talks to the LLM (Groq via the OpenAI SDK).
- Sends the current `PageObservation` + recent action history + task
  description.
- Uses **structured outputs** so the LLM must emit JSON matching the
  `ActionPlan` schema — no fragile parsing.
- Falls back to a deterministic `verify` plan if the API call fails.

### `agent/executor.py` — `ActionExecutor`
- Runs the **DOM probe** (`page.evaluate`) and returns a compact
  `PageObservation`.
- Dispatches each `ActionPlan` to the correct tool.
- Implements **intelligent element detection** with six fallback
  strategies (see §5).
- Performs the **verification** step that reads field values back from
  the DOM.

### `agent/memory.py` — `AgentMemory`
- Typed in-process state. No business logic, just a clean read/write
  surface.
- Stores: current URL, visited URLs, action history, screenshots,
  discovered elements, thoughts, fields filled, task status.

### `agent/models.py`
- Pydantic models that form the contract between layers:
  `PageObservation`, `ActionPlan`, `ActionResult`, `ExecutionReport`,
  `ElementDescriptor`, plus the `ActionType` / `ActionStatus` /
  `TaskStatus` enums.

### `tools/`
- One file per browser action.
- Each tool returns an `ActionResult` (never raises on expected
  failures), making the agent's control flow uniform.

### `utils/`
- `config.py` — `Settings` singleton from environment.
- `logger.py` — Rich console + rotating file handler.
- `helpers.py` — `slugify`, `timestamp_now`, `truncate`, etc.

---

## 3. Agent Workflow — the loop

```mermaid
flowchart TD
    Start([Start]) --> Bootstrap[Open browser<br/>Screenshot 'browser_opened'<br/>Navigate to TARGET_URL<br/>Screenshot 'page_loaded']
    Bootstrap --> Observe

    subgraph LOOP[" Observe → Think → Plan → Act → Verify "]
      Observe[Observe<br/>compact DOM snapshot] --> Done{Both fields<br/>filled &<br/>verified?}
      Done -- yes --> Finish([Finish — status=success])
      Done -- no --> Plan[Think + Plan<br/>Groq JSON output + Pydantic]
      Plan --> Act[Act<br/>ActionExecutor → Tool]
      Act --> Record[Update memory<br/>retry if FAILURE]
      Record --> Observe
    end

    Finish --> Report[Write report.json]
    Report --> End([Exit])
```

A run completes when **any** of:

1. The planner emits `next_action: finish`.
2. The deterministic "both fields filled and verified" short-circuit fires.
3. `AGENT_MAX_STEPS` is reached (terminates with `partial` status).
4. A fatal error propagates out of the loop (terminates with `failed`).

---

## 4. Planning Flow

```mermaid
sequenceDiagram
    participant A as BrowserAgent
    participant E as ActionExecutor
    participant P as LLMPlanner
    participant O as Groq (OpenAI API)

    A->>E: observe()
    E-->>A: PageObservation (compact)
    A->>P: decide_next_action(memory, observation)
    P->>P: build prompt (task + observation + history)
    P->>O: chat.completions(response_format={"type":"json_object"})
    O-->>P: JSON string
    P->>P: json.loads + Pydantic validate -> ActionPlan
    P-->>A: ActionPlan (validated by Pydantic)
    A->>E: execute(plan)
    E-->>A: ActionResult
    A->>A: memory.record_action(result)
```

Key prompting decisions:

- **No raw DOM** ever leaves the executor. The planner sees only
  `URL`, `Title`, `Inputs`, `Textareas`, `Buttons`, `Headings`.
- **History is short** — only the last 5 actions, formatted as a
  human-readable list, so the LLM stays focused.
- **Schema is strict** — the model is told to pick one of the closed
  set of `ActionType` values; "thought" and "reasoning" are required
  so the chain-of-thought is auditable.

---

## 5. Intelligent Element Detection

The agent does **not** rely on a single CSS selector. The fallback
chain is ordered cheap-first:

```mermaid
flowchart LR
    S1[1. Exact selector<br/>from planner] -->|miss| S2[2. Label match<br/>label, aria-label, aria-labelledby]
    S2 -->|miss| S3[3. Placeholder match]
    S3 -->|miss| S4[4. ARIA attributes<br/>role, accessible name]
    S4 -->|miss| S5[5. DOM analysis<br/>scored offline]
    S5 -->|miss| S6[6. LLM-assisted reasoning<br/>re-plan on next iteration]
```

The first four strategies run inside `_DOM_PROBE`'s JavaScript, the fifth
runs in Python (`_score_element`), and the sixth happens by handing the
planner the latest observation and letting it pick a new selector.

The scoring weighting reflects practical reliability:

| Signal | Weight |
| --- | --- |
| `name` attribute | 5 |
| `<label>` text | 4 |
| `placeholder` attribute | 3 |
| `role` attribute | 1 |

---

## 6. Memory Flow

```mermaid
flowchart LR
    subgraph AgentMemory
      direction TB
      U[current_url + visited_urls]
      H[action_history]
      S[screenshots]
      E[discovered_elements]
      T[thoughts]
      F[fields_filled]
      St[task_status]
      O[last_observation]
    end

    Executor -->|update_observation| O
    Executor -->|remember_element| E
    Tools -->|record_action| H
    Tools -->|screenshot_path| S
    Planner -->|add_thought| T
    Agent -->|mark_field_filled| F
    Agent -->|update_status| St
```

`AgentMemory` is *the* source of truth during a run. The planner reads
from it (recent actions, current progress, task description) and the
agent writes to it on every loop iteration.

At the end of the run, `BrowserAgent._build_report` projects memory
into an `ExecutionReport` which is serialised to `report.json`.

---

## 7. Error Recovery Strategy

### Per-tool retries with exponential backoff

Tools that hit the network or the DOM (`navigate_to_url`, `send_keys`)
implement a uniform retry policy driven by `Settings.agent_retry_*`:

| Attempt | Wait before retry |
| --- | --- |
| 1 | — |
| 2 | 1 second |
| 3 | 2 seconds |
| (fail) | 4 seconds (only used if `AGENT_RETRY_ATTEMPTS` > 3) |

After the budget is exhausted, the tool returns an `ActionResult` with
`status=FAILURE` and a human-readable `message`. **It never raises** for
expected failures — only the catastrophic case of the browser dying
propagates an exception.

### Agent-level recovery

When the executor returns `FAILURE`, the agent:

1. Logs a warning.
2. Records the failed action in memory.
3. Lets the next loop iteration re-observe the DOM and re-plan.

This means a missing selector doesn't end the run — the LLM gets a new
observation, sees the failure in the recent-actions history, and can
pick a different element.

### Send-keys fallback chain

If the planner's selector for `send_keys` fails, the executor uses
its offline detector (label / placeholder / ARIA / scored DOM match) to
pick an alternative selector and retries with the same text. The result
of *that* attempt is what gets recorded in memory.

### Fatal errors

If something truly catastrophic happens (browser crash, Python error
escaping a tool), `BrowserAgent.run`'s top-level `except` catches it,
flips the task status to `failed`, and still writes a `report.json` so
the operator can debug the failure offline. The browser is always
closed in `finally` — no orphan Chromium processes.

---

## 8. Concepts Demonstrated (Viva Cheat-Sheet)

| Concept | Where it lives |
| --- | --- |
| **Agentic AI** | `BrowserAgent` runs an autonomous loop until task completion. |
| **Tool calling** | `ActionExecutor.execute()` dispatches to typed tools. |
| **Planning** | `LLMPlanner.decide_next_action()` with structured outputs. |
| **Reasoning** | Required `thought` + `reasoning` fields on every plan. |
| **Memory** | `AgentMemory` persists state across iterations. |
| **Verification** | `_verify` reads typed values back from the DOM. |
| **Browser automation** | Playwright + isolated tools in `tools/`. |
| **Error recovery** | Retries with exponential backoff + offline fallback. |
| **Structured outputs** | Groq `response_format={"type":"json_object"}` + Pydantic validation. |
| **DOM summarisation** | `_DOM_PROBE` keeps prompts cheap. |

---

## 9. Extension Points

- **New tools** — add a file under `tools/`, expose it in
  `tools/__init__.py`, add an `ActionType` enum value, and an
  executor branch.
- **New tasks** — swap the constructor argument of `BrowserAgent` for a
  different task description; the prompt is already task-agnostic.
- **Different LLM provider** — replace `LLMPlanner._client` with any
  client that returns JSON matching `ActionPlan`. The rest of the
  system is provider-agnostic.

---

## 10. File Map

```
agent/                    ── Reasoning + orchestration
  browser_agent.py        ── Top-level run() loop
  planner.py              ── Groq client (openai SDK) + JSON validation
  executor.py             ── Dispatch + DOM probe + detection
  memory.py               ── Typed state
  models.py               ── Pydantic contracts

tools/                    ── Single-action browser ops
  open_browser.py
  navigate.py
  screenshot.py
  click.py
  send_keys.py
  scroll.py
  double_click.py

utils/                    ── Cross-cutting infra
  config.py
  logger.py
  helpers.py

screenshots/  logs/       ── Runtime artefacts
main.py                   ── CLI entry point
```
