"""Tool-calling LLM orchestrator, multi-turn session state, and hardware JSON cache."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import httpx
from google import genai
from google.genai import types

from src.config import Settings, get_settings
from src.executor import HardwareExecutor, SecurityViolationError, validate_tool_id
from src.tools.hardware import HardwareToolRunner


@dataclass
class ExecutedToolTrace:
    """Audit record of a single tool invocation for CLI/Web UI real-time inspection."""

    tool_id: str
    cache_hit: bool
    ok: bool
    timestamp_utc: str
    execution_mode: str
    commands_executed: list[dict[str, Any]]
    files_read: list[str]
    result: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_id": self.tool_id,
            "cache_hit": self.cache_hit,
            "ok": self.ok,
            "timestamp_utc": self.timestamp_utc,
            "execution_mode": self.execution_mode,
            "commands_executed": self.commands_executed,
            "files_read": self.files_read,
            "result": self.result,
        }


@dataclass
class AssistantResponse:
    """Final response returned for a user turn."""

    answer: str
    provider: str
    model: str
    execution_mode: str
    tool_traces: list[ExecutedToolTrace] = field(default_factory=list)
    cached_tools: list[str] = field(default_factory=list)


class AgentConfigurationError(RuntimeError):
    """Raised when the configured LLM provider is missing credentials or unreachable."""


class HardwareAssistantAgent:
    """Multi-turn hardware Q&A orchestrator supporting Gemini and local Ollama."""

    MAX_TOOL_ROUNDS = 8

    def __init__(
        self,
        settings: Settings | None = None,
        executor: HardwareExecutor | None = None,
        gemini_client: Any | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.executor = executor or HardwareExecutor(
            mode=self.settings.hw_execution_mode,
            timeout=self.settings.hw_command_timeout,
        )
        self.tool_runner = HardwareToolRunner(self.executor)
        self._gemini_client = gemini_client

        # Multi-turn conversation state & hardware JSON cache
        self.hardware_cache: dict[str, dict[str, Any]] = {}
        self.all_tool_traces: list[ExecutedToolTrace] = []
        self.chat_history: list[dict[str, str]] = []
        self._gemini_contents: list[types.Content] = []
        self._ollama_messages: list[dict[str, Any]] = []

    def reset_session(self, clear_cache: bool = True) -> None:
        """Clear conversation history and optionally the hardware JSON cache."""
        self.chat_history.clear()
        self._gemini_contents.clear()
        self._ollama_messages.clear()
        if clear_cache:
            self.hardware_cache.clear()
            self.all_tool_traces.clear()

    def clear_cache(self) -> None:
        """Clear only the hardware JSON cache."""
        self.hardware_cache.clear()

    def refresh_capabilities(self) -> dict[str, Any]:
        """Re-run binary discovery and return capability status."""
        caps = self.executor.refresh_discovery()
        return {
            tool_id: {
                "available": cap.available,
                "mode": cap.mode,
                "degraded": cap.degraded,
                "detail": cap.detail,
                "missing_permissions": cap.missing_permissions,
            }
            for tool_id, cap in caps.items()
        }

    def run_tool_with_cache(self, tool_id: str, force_refresh: bool = False) -> ExecutedToolTrace:
        """Validate tool_id, consult hardware cache, and execute if needed."""
        validate_tool_id(tool_id)

        if not force_refresh and tool_id in self.hardware_cache:
            cached = self.hardware_cache[tool_id]
            trace = ExecutedToolTrace(
                tool_id=tool_id,
                cache_hit=True,
                ok=bool(cached.get("ok", True)),
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                execution_mode=str(cached.get("execution_mode", self.executor.mode)),
                commands_executed=list(cached.get("commands_executed", [])),
                files_read=list(cached.get("files_read", [])),
                result=cached,
            )
            self.all_tool_traces.append(trace)
            return trace

        result = self.tool_runner.execute_tool(tool_id)
        self.hardware_cache[tool_id] = result
        trace = ExecutedToolTrace(
            tool_id=tool_id,
            cache_hit=False,
            ok=bool(result.get("ok", False)),
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            execution_mode=str(result.get("execution_mode", self.executor.mode)),
            commands_executed=list(result.get("commands_executed", [])),
            files_read=list(result.get("files_read", [])),
            result=result,
        )
        self.all_tool_traces.append(trace)
        return trace

    def _build_system_prompt(self) -> str:
        available = self.tool_runner.get_available_tool_schemas()
        tools_summary = "\n".join(f"- `{t['tool_id']}`: {t['description']}" for t in available)

        cache_section = ""
        if self.hardware_cache:
            cached_payload = {
                tid: payload.get("data") for tid, payload in self.hardware_cache.items()
            }
            cache_section = (
                "\n\n### VERIFIED SESSION HARDWARE CACHE\n"
                "You may reuse these already-verified JSON facts for follow-up questions without "
                "redundant calls unless the user asks to refresh live readings:\n"
                f"```json\n{json.dumps(cached_payload, indent=2)}\n```"
            )

        demo_instruction = ""
        if self.executor.is_demo_mode:
            demo_instruction = (
                f"\n- Active Execution Mode: {self.executor.mode_banner}. "
                "Clearly mention when appropriate that these figures come from the cross-platform "
                "Linux demo fixture (do NOT conflate `host_psutil_snapshot` with the simulated Linux hardware)."
            )

        return (
            "You are a strictly grounded Local Linux Hardware Q&A Assistant.\n"
            "Your job is to answer questions about the host laptop's hardware specifications and upgradeability "
            "using ONLY verified JSON returned by your allow-listed hardware inspection tools.\n\n"
            "### STRICT ANTI-HALLUCINATION & SECURITY RULES\n"
            "1. NEVER guess, assume, or extrapolate hardware specifications from general knowledge about a laptop model.\n"
            "2. ALWAYS call the relevant tool(s) before answering a hardware question unless the exact verified data is already "
            "in the VERIFIED SESSION HARDWARE CACHE below.\n"
            "3. If a field in the tool JSON is `\"Unknown\"`, `null`, or listed in `limitations`, explicitly state that it "
            "could not be determined under current system permissions or available tools, and mention the exact `suggested_command` "
            "or permission fix from the tool output (for example, running `sudo ./scripts/setup_sudoers.sh` for `dmidecode`).\n"
            "4. For upgrade questions (e.g., RAM or SSD upgrades), rely strictly on observed slot counts, `max_supported_capacity_gb`, "
            "memory type/speed, and detected storage devices. If physical empty M.2 slot count cannot be verified from software "
            "alone (`lsblk` only shows connected drives), state that limitation clearly.\n"
            "5. NEVER invent shell commands to run. You only invoke registered tool functions.\n"
            f"{demo_instruction}\n\n"
            "### AVAILABLE DISCOVERED TOOLS\n"
            f"{tools_summary}"
            f"{cache_section}"
        )

    def ask(self, user_message: str) -> AssistantResponse:
        """Process a user question using the configured LLM provider with deterministic tool calling."""
        question = user_message.strip()
        if not question:
            raise ValueError("Question cannot be empty.")

        provider = self.settings.llm_provider
        if provider == "gemini":
            return self._ask_gemini(question)
        if provider == "ollama":
            return self._ask_ollama(question)
        raise AgentConfigurationError(f"Unsupported LLM_PROVIDER: {provider}")

    def _get_gemini_client(self) -> Any:
        if self._gemini_client is not None:
            return self._gemini_client
        api_key = (self.settings.gemini_api_key or "").strip()
        if not api_key or api_key == "your_gemini_api_key_here":
            raise AgentConfigurationError(
                "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in .env or switch to LLM_PROVIDER=ollama."
            )
        self._gemini_client = genai.Client(api_key=api_key)
        return self._gemini_client

    def _build_gemini_tool(self) -> types.Tool | None:
        schemas = self.tool_runner.get_available_tool_schemas()
        if not schemas:
            return None
        declarations = [
            types.FunctionDeclaration(
                name=item["tool_id"],
                description=item["description"],
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "force_refresh": {
                            "type": "boolean",
                            "description": "Set true only if live state must be re-read instead of using the session cache.",
                        }
                    },
                    "required": [],
                },
            )
            for item in schemas
        ]
        return types.Tool(function_declarations=declarations)

    def _ask_gemini(self, question: str) -> AssistantResponse:
        client = self._get_gemini_client()
        gemini_tool = self._build_gemini_tool()
        turn_traces: list[ExecutedToolTrace] = []

        self._gemini_contents.append(
            types.Content(role="user", parts=[types.Part.from_text(text=question)])
        )

        final_text = ""
        for _ in range(self.MAX_TOOL_ROUNDS):
            config = types.GenerateContentConfig(
                system_instruction=self._build_system_prompt(),
                tools=[gemini_tool] if gemini_tool else None,
                temperature=0.1,
            )
            response = client.models.generate_content(
                model=self.settings.gemini_model,
                contents=self._gemini_contents,
                config=config,
            )

            candidate_content = (
                response.candidates[0].content
                if getattr(response, "candidates", None) and response.candidates[0].content
                else None
            )
            if candidate_content is not None:
                self._gemini_contents.append(candidate_content)

            function_calls = getattr(response, "function_calls", None) or []
            if not function_calls:
                final_text = (getattr(response, "text", None) or "").strip()
                break

            response_parts: list[types.Part] = []
            for fc in function_calls:
                fc_name = getattr(fc, "name", "")
                fc_args = getattr(fc, "args", None) or {}
                fc_id = getattr(fc, "id", None)
                force_refresh = bool(fc_args.get("force_refresh", False)) if isinstance(fc_args, dict) else False

                try:
                    trace = self.run_tool_with_cache(fc_name, force_refresh=force_refresh)
                    turn_traces.append(trace)
                    payload = trace.result
                except SecurityViolationError as sec_err:
                    payload = {"ok": False, "error": str(sec_err)}

                response_parts.append(
                    types.Part.from_function_response(
                        name=fc_name,
                        response=payload,
                        id=fc_id,
                    )
                )

            self._gemini_contents.append(types.Content(role="user", parts=response_parts))

        if not final_text:
            final_text = "Unable to generate a grounded response after maximum tool iterations."

        self.chat_history.append({"role": "user", "content": question})
        self.chat_history.append({"role": "assistant", "content": final_text})

        return AssistantResponse(
            answer=final_text,
            provider="gemini",
            model=self.settings.gemini_model,
            execution_mode=self.executor.mode,
            tool_traces=turn_traces,
            cached_tools=sorted(self.hardware_cache.keys()),
        )

    def _build_ollama_tools(self) -> list[dict[str, Any]]:
        schemas = self.tool_runner.get_available_tool_schemas()
        return [
            {
                "type": "function",
                "function": {
                    "name": item["tool_id"],
                    "description": item["description"],
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "force_refresh": {
                                "type": "boolean",
                                "description": "Set true only if live state must be re-read instead of using the session cache.",
                            }
                        },
                        "required": [],
                    },
                },
            }
            for item in schemas
        ]

    @staticmethod
    def _extract_inline_json_tool_call(content: str) -> list[dict[str, Any]]:
        """Fallback parser if a local Ollama model emits a JSON tool call in text."""
        match = re.search(r"\{[^{}]*\"name\"\s*:\s*\"([a-zA-Z0-9_]+)\"[^{}]*\}", content)
        if not match:
            return []
        try:
            obj = json.loads(match.group(0))
            name = obj.get("name")
            args = obj.get("arguments") or {}
            if isinstance(name, str):
                return [{"function": {"name": name, "arguments": args if isinstance(args, dict) else {}}}]
        except json.JSONDecodeError:
            return []
        return []

    def _ask_ollama(self, question: str) -> AssistantResponse:
        tools = self._build_ollama_tools()
        turn_traces: list[ExecutedToolTrace] = []
        self._ollama_messages.append({"role": "user", "content": question})

        url = f"{self.settings.ollama_base_url.rstrip('/')}/api/chat"
        final_text = ""

        try:
            with httpx.Client(timeout=90.0) as client:
                for _ in range(self.MAX_TOOL_ROUNDS):
                    messages = [{"role": "system", "content": self._build_system_prompt()}, *self._ollama_messages]
                    body: dict[str, Any] = {
                        "model": self.settings.ollama_model,
                        "messages": messages,
                        "tools": tools,
                        "stream": False,
                        "options": {"temperature": 0.1},
                    }
                    resp = client.post(url, json=body)
                    resp.raise_for_status()
                    data = resp.json()
                    msg = data.get("message") or {}
                    self._ollama_messages.append(msg)

                    tool_calls = msg.get("tool_calls") or []
                    if not tool_calls and msg.get("content"):
                        tool_calls = self._extract_inline_json_tool_call(msg["content"])

                    if not tool_calls:
                        final_text = str(msg.get("content") or "").strip()
                        break

                    for tc in tool_calls:
                        fn = tc.get("function") or {}
                        fn_name = str(fn.get("name") or "")
                        fn_args = fn.get("arguments") or {}
                        if isinstance(fn_args, str):
                            try:
                                fn_args = json.loads(fn_args)
                            except json.JSONDecodeError:
                                fn_args = {}
                        force_refresh = bool(fn_args.get("force_refresh", False)) if isinstance(fn_args, dict) else False

                        try:
                            trace = self.run_tool_with_cache(fn_name, force_refresh=force_refresh)
                            turn_traces.append(trace)
                            payload = trace.result
                        except SecurityViolationError as sec_err:
                            payload = {"ok": False, "error": str(sec_err)}

                        self._ollama_messages.append(
                            {
                                "role": "tool",
                                "content": json.dumps(payload),
                            }
                        )
        except httpx.HTTPError as exc:
            raise AgentConfigurationError(
                f"Failed to communicate with Ollama at {self.settings.ollama_base_url}: {exc}. "
                "Ensure Ollama is running (`ollama serve`) and the model is pulled."
            ) from exc

        if not final_text:
            final_text = "Unable to generate a grounded response from Ollama after maximum tool iterations."

        self.chat_history.append({"role": "user", "content": question})
        self.chat_history.append({"role": "assistant", "content": final_text})

        return AssistantResponse(
            answer=final_text,
            provider="ollama",
            model=self.settings.ollama_model,
            execution_mode=self.executor.mode,
            tool_traces=turn_traces,
            cached_tools=sorted(self.hardware_cache.keys()),
        )
