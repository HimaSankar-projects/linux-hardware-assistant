"""FastAPI single-page chat server with live tool and JSON inspector."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.agent import AgentConfigurationError, HardwareAssistantAgent
from src.config import Settings, get_settings
from src.executor import HardwareExecutor, SecurityViolationError

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)


def create_web_app(
    settings: Settings | None = None,
    agent: HardwareAssistantAgent | None = None,
) -> FastAPI:
    """Create the FastAPI web application backed by a shared HardwareAssistantAgent."""
    cfg = settings or get_settings()
    app_agent = agent or HardwareAssistantAgent(
        settings=cfg,
        executor=HardwareExecutor(mode=cfg.hw_execution_mode, timeout=cfg.hw_command_timeout),
    )

    app = FastAPI(title="Local Linux Hardware Q&A Assistant", version="1.0.0")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "execution_mode": app_agent.executor.mode}

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        if not STATIC_INDEX.is_file():
            raise HTTPException(status_code=500, detail="Web UI index.html not found.")
        return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        return {
            "execution_mode": app_agent.executor.mode,
            "mode_banner": app_agent.executor.mode_banner,
            "provider": app_agent.settings.llm_provider,
            "model": (
                app_agent.settings.gemini_model
                if app_agent.settings.llm_provider == "gemini"
                else app_agent.settings.ollama_model
            ),
            "available_tools": app_agent.tool_runner.get_available_tool_schemas(),
            "capabilities": app_agent.refresh_capabilities(),
            "cached_tools": sorted(app_agent.hardware_cache.keys()),
        }

    @app.post("/api/chat")
    def chat(req: ChatRequest) -> dict[str, Any]:
        try:
            resp = app_agent.ask(req.message)
        except AgentConfigurationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Assistant error: {exc}") from exc

        return {
            "answer": resp.answer,
            "provider": resp.provider,
            "model": resp.model,
            "execution_mode": resp.execution_mode,
            "cached_tools": resp.cached_tools,
            "tool_traces": [t.to_dict() for t in resp.tool_traces],
        }

    @app.post("/api/inspect/{tool_id}")
    def inspect_tool(tool_id: str, force_refresh: bool = False) -> dict[str, Any]:
        try:
            trace = app_agent.run_tool_with_cache(tool_id, force_refresh)
        except SecurityViolationError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        return {
            "trace": trace.to_dict(),
            "cached_tools": sorted(app_agent.hardware_cache.keys()),
        }

    @app.post("/api/reset")
    def reset_session() -> dict[str, Any]:
        app_agent.reset_session(clear_cache=True)
        return {"ok": True, "cached_tools": []}

    return app
