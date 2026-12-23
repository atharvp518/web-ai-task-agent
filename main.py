from __future__ import annotations

import asyncio
import sys

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

import json
import logging
import os
import re
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncGenerator
from urllib.parse import urlparse

from browser_use import Agent, Browser, ChatGoogle, setup_logging
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
STATIC_INDEX_PATH = BASE_DIR / "static" / "index.html"
PLACEHOLDER_API_KEY = "your_gemini_api_key_here"
GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3-flash-preview",
]
MAX_RETRY_ATTEMPTS = 3
RETRY_BACKOFF_SECONDS = (3, 5)
STEP_LOG_PATTERN = re.compile(r"^step\s+(\d+)\s*:\s*(.*)$", re.IGNORECASE | re.DOTALL)

load_dotenv()

app = FastAPI(
    title="Universal AI Web Agent",
    description="Autonomous AI browser agent for live web navigation and structured extraction.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ExtractedItem(BaseModel):
    category: str = Field(default="General", description="Category or grouping of the extracted item.")
    name: str = Field(..., description="Primary name or title of the listing or item.")
    rating: str | None = Field(default=None, description="Rating, score, or review count if available.")
    location_or_address: str | None = Field(default=None, description="Street address, area, city, or source location.")
    contact_or_price: str | None = Field(default=None, description="Phone number, contact info, or price if available.")
    details: str | None = Field(default=None, description="Additional relevant details, URL, or summary notes.")


class AgentExtractionResult(BaseModel):
    summary: str = Field(..., description="Concise summary of what was searched and extracted.")
    items: list[ExtractedItem] = Field(default_factory=list, description="Structured list of extracted items.")


class AgentRunRequest(BaseModel):
    url: str = Field(..., min_length=1, description="Target website URL to visit.")
    prompt: str = Field(..., min_length=1, description="Plain-English extraction or navigation instruction.")
    max_items: int = Field(default=15, ge=0, le=10000, description="Maximum number of items to extract (0 to 10000).")
    headless: bool = Field(default=False, description="Run Chromium in headless mode when True.")


class QueueLogHandler(logging.Handler):
    """Logging handler that forwards browser_use log records to an asyncio.Queue."""

    def __init__(self, loop: asyncio.AbstractEventLoop, queue: asyncio.Queue[dict[str, Any] | None]) -> None:
        super().__init__(level=logging.INFO)
        self.loop = loop
        self.queue = queue

    def emit(self, record: logging.LogRecord) -> None:
        try:
            raw_message = self.format(record) if self.formatter else record.getMessage()
            step_num: int | None = None
            clean_message = raw_message

            match = STEP_LOG_PATTERN.match(raw_message.strip())
            if match:
                step_num = int(match.group(1))
                clean_message = match.group(2).strip() or raw_message

            payload: dict[str, Any] = {
                "type": "log",
                "step": step_num,
                "level": record.levelname,
                "message": clean_message,
                "timestamp": datetime.fromtimestamp(record.created).strftime("%H:%M:%S"),
            }
            if not self.loop.is_closed():
                self.loop.call_soon_threadsafe(self.queue.put_nowait, payload)
        except Exception:
            self.handleError(record)


def _get_api_key() -> str:
    """Reload .env so user edits take effect without requiring a server restart."""
    load_dotenv(dotenv_path=BASE_DIR / ".env", override=True)
    api_key = (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key or api_key == PLACEHOLDER_API_KEY:
        raise ValueError(
            "GOOGLE_API_KEY is missing or still set to the placeholder value. "
            "Open .env and set your Gemini API key before running the agent."
        )
    return api_key


def _extract_allowed_domains(url: str) -> list[str]:
    """Restrict the browser strictly to the target URL's domain and subdomains."""
    parsed = urlparse(url.strip())
    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        raise ValueError("Invalid Target URL: please provide a full URL such as https://www.justdial.com")
    base = hostname[4:] if hostname.startswith("www.") else hostname
    domains = [hostname]
    if base != hostname:
        domains.append(base)
    domains.append(f"*.{base}")
    return domains


def _build_task_instruction(req: AgentRunRequest) -> str:
    limit_text = (
        "Collect all relevant items you can find."
        if req.max_items == 0
        else f"Collect up to {req.max_items} relevant items."
    )
    return (
        f"Start by navigating directly to {req.url}.\n"
        f"Task: {req.prompt}\n"
        f"Important: Stay strictly on {req.url} and its own domain. Never navigate to or search on any other website.\n"
        f"{limit_text} Handle any popups, cookie banners, or location prompts "
        f"as needed, avoid getting stuck on login walls, and return clean structured data matching the output schema."
    )


def _build_agent_and_browser(
    req: AgentRunRequest, model: str = GEMINI_MODELS[0]
) -> tuple[Agent, Browser]:
    api_key = _get_api_key()
    llm = ChatGoogle(model=model, api_key=api_key)
    allowed_domains = _extract_allowed_domains(req.url)
    browser = Browser(kind="chromium", headless=req.headless, allowed_domains=allowed_domains)
    agent = Agent(
        task=_build_task_instruction(req),
        llm=llm,
        browser=browser,
        output_model_schema=AgentExtractionResult,
        judge=False,
    )
    return agent, browser


def _is_model_not_found_error(exc: Exception) -> bool:
    """Return True when Gemini returns a 404 / NOT_FOUND model error."""
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(token in text for token in ("404", "not_found", "modelnotfounderror", "no longer available"))


def _is_transient_model_error(exc: Exception) -> bool:
    """Return True when Gemini returns a transient 503 / UNAVAILABLE high-demand error."""
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(
        token in text
        for token in ("503", "unavailable", "modelunavailableerror", "high demand", "overloaded")
    )


async def _run_agent_with_retries(
    req: AgentRunRequest,
    log_callback: Any | None = None,
) -> AgentExtractionResult:
    """Run the browser agent with automatic backoff and model fallback on 404/503."""
    for attempt in range(1, MAX_RETRY_ATTEMPTS + 1):
        model_name = GEMINI_MODELS[min(attempt - 1, len(GEMINI_MODELS) - 1)]
        browser: Browser | None = None
        try:
            if log_callback is not None:
                log_callback("INFO", f"Attempt {attempt}/{MAX_RETRY_ATTEMPTS} using model '{model_name}'...")
            agent, browser = _build_agent_and_browser(req, model=model_name)
            history = await agent.run(max_steps=35)
            return _extract_structured_result(history)
        except Exception as exc:
            is_not_found = _is_model_not_found_error(exc)
            is_transient = _is_transient_model_error(exc)
            if (is_not_found or is_transient) and attempt < MAX_RETRY_ATTEMPTS:
                next_model = GEMINI_MODELS[min(attempt, len(GEMINI_MODELS) - 1)]
                delay = 0 if is_not_found else RETRY_BACKOFF_SECONDS[min(attempt - 1, len(RETRY_BACKOFF_SECONDS) - 1)]
                reason = "404/NOT_FOUND" if is_not_found else "503/UNAVAILABLE"
                if log_callback is not None:
                    log_callback(
                        "WARNING",
                        f"Gemini API {reason} on '{model_name}'. "
                        + (f"Switching immediately to '{next_model}'..." if delay == 0 else f"Retrying in {delay}s with '{next_model}'..."),
                    )
                if delay > 0:
                    await asyncio.sleep(delay)
                continue
            raise
        finally:
            if browser is not None:
                with suppress(Exception):
                    await browser.stop()

    raise RuntimeError("Agent execution failed after maximum retry attempts.")


def _extract_structured_result(history: Any) -> AgentExtractionResult:
    structured = getattr(history, "structured_output", None)
    if isinstance(structured, AgentExtractionResult):
        return structured
    if isinstance(structured, dict):
        return AgentExtractionResult.model_validate(structured)

    final_fn = getattr(history, "final_result", None)
    final_raw = final_fn() if callable(final_fn) else None
    if isinstance(final_raw, AgentExtractionResult):
        return final_raw
    if isinstance(final_raw, dict):
        return AgentExtractionResult.model_validate(final_raw)
    if isinstance(final_raw, str) and final_raw.strip():
        try:
            return AgentExtractionResult.model_validate_json(final_raw)
        except Exception:
            pass

    errors_fn = getattr(history, "errors", None)
    errors = errors_fn() if callable(errors_fn) else []
    error_detail = "; ".join(str(e) for e in errors if e) if errors else "Agent did not return structured output."
    raise RuntimeError(f"Structured extraction failed: {error_detail}")


def _attach_browser_use_log_handler(handler: QueueLogHandler) -> tuple[logging.Logger, int, str | None]:
    """Attach QueueLogHandler to browser_use logger and ensure INFO logs are not suppressed."""
    prev_env_level = os.environ.get("BROWSER_USE_LOGGING_LEVEL")
    if prev_env_level and prev_env_level.strip().lower() in {"warning", "error", "critical"}:
        os.environ["BROWSER_USE_LOGGING_LEVEL"] = "info"

    bu_logger = setup_logging(level="info")
    prev_level = bu_logger.level
    if prev_level == logging.NOTSET or prev_level > logging.INFO:
        bu_logger.setLevel(logging.INFO)
    bu_logger.addHandler(handler)
    return bu_logger, prev_level, prev_env_level


def _detach_browser_use_log_handler(
    bu_logger: logging.Logger,
    handler: QueueLogHandler,
    prev_level: int,
    prev_env_level: str | None,
) -> None:
    bu_logger.removeHandler(handler)
    bu_logger.setLevel(prev_level)
    if prev_env_level is None:
        os.environ.pop("BROWSER_USE_LOGGING_LEVEL", None)
    else:
        os.environ["BROWSER_USE_LOGGING_LEVEL"] = prev_env_level


def _sse_format(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _now_ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


async def _stream_agent_events(req: AgentRunRequest) -> AsyncGenerator[str, None]:
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    handler = QueueLogHandler(loop=loop, queue=queue)
    bu_logger, prev_level, prev_env_level = _attach_browser_use_log_handler(handler)

    agent_task: asyncio.Task[Any] | None = None

    def _push_status_log(level: str, message: str) -> None:
        queue.put_nowait({
            "type": "log",
            "step": None,
            "level": level,
            "message": message,
            "timestamp": _now_ts(),
        })

    try:
        yield _sse_format({
            "type": "log",
            "step": None,
            "level": "INFO",
            "message": f"Initializing Chromium agent for {req.url}...",
            "timestamp": _now_ts(),
        })

        async def _run_and_signal() -> AgentExtractionResult:
            try:
                return await _run_agent_with_retries(req, log_callback=_push_status_log)
            finally:
                # Signal the SSE consumer that log production has finished.
                queue.put_nowait(None)

        agent_task = asyncio.create_task(_run_and_signal())

        while True:
            try:
                item = await asyncio.wait_for(queue.get(), timeout=15.0)
            except asyncio.TimeoutError:
                if agent_task.done():
                    break
                yield ": keep-alive\n\n"
                continue

            if item is None:
                break
            yield _sse_format(item)

        # Drain any trailing log entries queued around task completion.
        while not queue.empty():
            trailing = queue.get_nowait()
            if trailing is not None:
                yield _sse_format(trailing)

        extraction = await agent_task
        yield _sse_format({
            "type": "result",
            "data": extraction.model_dump(),
            "timestamp": _now_ts(),
        })

    except asyncio.CancelledError:
        if agent_task and not agent_task.done():
            agent_task.cancel()
            with suppress(BaseException):
                await agent_task
        raise
    except Exception as exc:
        if agent_task and not agent_task.done():
            agent_task.cancel()
            with suppress(BaseException):
                await agent_task
        yield _sse_format({
            "type": "error",
            "message": str(exc),
            "timestamp": _now_ts(),
        })
    finally:
        _detach_browser_use_log_handler(bu_logger, handler, prev_level, prev_env_level)


@app.get("/", include_in_schema=False)
async def serve_index() -> FileResponse:
    if not STATIC_INDEX_PATH.is_file():
        raise HTTPException(status_code=404, detail="static/index.html not found.")
    return FileResponse(STATIC_INDEX_PATH)


@app.get("/health")
async def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/run-agent", response_model=AgentExtractionResult)
async def run_agent(req: AgentRunRequest) -> AgentExtractionResult:
    try:
        return await _run_agent_with_retries(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/stream-agent")
async def stream_agent_post(req: AgentRunRequest) -> StreamingResponse:
    return StreamingResponse(
        _stream_agent_events(req),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/stream-agent")
async def stream_agent_get(
    url: str = Query(..., min_length=1),
    prompt: str = Query(..., min_length=1),
    max_items: int = Query(default=15, ge=0, le=10000),
    headless: bool = Query(default=False),
) -> StreamingResponse:
    req = AgentRunRequest(url=url, prompt=prompt, max_items=max_items, headless=headless)
    return StreamingResponse(
        _stream_agent_events(req),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
