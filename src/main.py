"""Entry point for the Local Linux Hardware Q&A Assistant (--cli and --web)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import typer
import uvicorn
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

from src.agent import AgentConfigurationError, ExecutedToolTrace, HardwareAssistantAgent
from src.config import Settings, get_settings
from src.executor import HardwareExecutor, SecurityViolationError
from src.web import create_web_app

app = typer.Typer(
    name="hw-assistant",
    add_completion=False,
    help="Deterministic, allow-listed Local Linux Hardware Q&A Assistant.",
)
console = Console()


def _build_settings(provider: str | None, demo: bool) -> Settings:
    base = get_settings()
    updates: dict[str, object] = {}
    if provider:
        normalized = provider.strip().lower()
        if normalized not in ("gemini", "ollama"):
            raise typer.BadParameter("Provider must be 'gemini' or 'ollama'.")
        updates["llm_provider"] = normalized
    if demo:
        updates["hw_execution_mode"] = "demo"
    return base.model_copy(update=updates) if updates else base


def _render_capabilities_table(agent: HardwareAssistantAgent) -> Table:
    table = Table(title="Discovered Hardware Tools (ALLOW_LISTED_TOOLS)", show_lines=False)
    table.add_column("Tool ID", style="cyan", no_wrap=True)
    table.add_column("Status", style="bold")
    table.add_column("Details", style="white")
    for tool_id, cap in agent.executor.capabilities.items():
        if not cap.available:
            status = "[red]UNAVAILABLE[/red]"
        elif cap.degraded:
            status = "[yellow]FALLBACK[/yellow]"
        else:
            status = "[green]READY[/green]"
        detail = cap.detail
        if cap.missing_permissions:
            detail = f"{detail} ({'; '.join(cap.missing_permissions)})"
        table.add_row(tool_id, status, detail)
    return table


def _render_tool_traces(traces: list[ExecutedToolTrace]) -> None:
    if not traces:
        return
    table = Table(title="Executed Tools Audit", show_lines=False, border_style="dim")
    table.add_column("Tool ID", style="cyan", no_wrap=True)
    table.add_column("Source", no_wrap=True)
    table.add_column("Executed Command / Files", style="dim")
    for tr in traces:
        src_badge = "[blue]CACHE HIT[/blue]" if tr.cache_hit else "[green]LIVE EXEC[/green]"
        cmds = ", ".join(" ".join(c.get("executed_argv") or [c.get("command_id", "")]) for c in tr.commands_executed)
        files = ", ".join(tr.files_read)
        detail = " | ".join(part for part in (cmds, files) if part) or "-"
        table.add_row(tr.tool_id, src_badge, detail)
    console.print(table)


def _run_inspect_all(agent: HardwareAssistantAgent) -> None:
    console.print(Panel.fit(agent.executor.mode_banner, title="Hardware Inspection Snapshot", border_style="cyan"))
    for tool_id in agent.executor.get_available_tool_ids():
        trace = agent.run_tool_with_cache(tool_id)
        pretty = json.dumps(trace.result.get("data"), indent=2)
        console.print(
            Panel(
                Syntax(pretty, "json", theme="monokai", word_wrap=True),
                title=f"[bold cyan]{tool_id}[/bold cyan] ({trace.execution_mode})",
                border_style="blue",
            )
        )


def _run_cli_chat(agent: HardwareAssistantAgent) -> None:
    model_name = (
        agent.settings.gemini_model
        if agent.settings.llm_provider == "gemini"
        else agent.settings.ollama_model
    )
    mode_style = "yellow" if agent.executor.is_demo_mode else "green"
    console.print(
        Panel.fit(
            f"[bold]Local Linux Hardware Q&A Assistant[/bold]\n"
            f"Mode: [{mode_style}]{agent.executor.mode_banner}[/{mode_style}]\n"
            f"LLM Engine: [cyan]{agent.settings.llm_provider}[/cyan] ([bold]{model_name}[/bold])\n"
            f"Commands: [dim]/tools, /inspect <tool_id>, /cache, /refresh, /clear, /help, /exit[/dim]",
            border_style="cyan",
        )
    )
    console.print(_render_capabilities_table(agent))

    while True:
        try:
            user_input = console.input("\n[bold cyan]You>[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if not user_input:
            continue

        if user_input.lower() in ("/exit", "/quit", "exit", "quit"):
            console.print("[dim]Goodbye.[/dim]")
            break

        if user_input.lower() == "/help":
            console.print(
                "Slash commands:\n"
                "  /tools              Show discovered hardware tools & permission status\n"
                "  /inspect <tool_id>  Execute a single allow-listed tool and print JSON\n"
                "  /cache              List cached tool results in this session\n"
                "  /refresh            Clear cache and re-run tool binary discovery\n"
                "  /clear              Clear conversation history and hardware cache\n"
                "  /exit               Quit the assistant"
            )
            continue

        if user_input.lower() == "/tools":
            agent.refresh_capabilities()
            console.print(_render_capabilities_table(agent))
            continue

        if user_input.lower() == "/cache":
            if not agent.hardware_cache:
                console.print("[dim]Hardware cache is currently empty.[/dim]")
            else:
                console.print(f"[cyan]Cached tools:[/cyan] {', '.join(sorted(agent.hardware_cache.keys()))}")
            continue

        if user_input.lower() == "/refresh":
            agent.clear_cache()
            agent.refresh_capabilities()
            console.print("[green]Hardware cache cleared and capabilities re-discovered.[/green]")
            continue

        if user_input.lower() == "/clear":
            agent.reset_session(clear_cache=True)
            console.print("[green]Session conversation history and hardware cache cleared.[/green]")
            continue

        if user_input.lower().startswith("/inspect"):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2:
                console.print("[yellow]Usage: /inspect <tool_id>[/yellow]")
                continue
            target_tool = parts[1].strip()
            try:
                trace = agent.run_tool_with_cache(target_tool)
                console.print(
                    Syntax(json.dumps(trace.result, indent=2), "json", theme="monokai", word_wrap=True)
                )
            except SecurityViolationError as exc:
                console.print(f"[red]{exc}[/red]")
            continue

        with console.status("[cyan]Inspecting hardware & reasoning...[/cyan]", spinner="dots"):
            try:
                reply = agent.ask(user_input)
            except AgentConfigurationError as exc:
                console.print(Panel(str(exc), title="Configuration Error", border_style="red"))
                continue
            except Exception as exc:
                console.print(Panel(f"Unexpected error: {exc}", title="Error", border_style="red"))
                continue

        _render_tool_traces(reply.tool_traces)
        console.print(
            Panel(
                Markdown(reply.answer),
                title=f"[bold green]Assistant[/bold green] ({reply.provider}:{reply.model})",
                border_style="green",
            )
        )


@app.command()
def main(
    cli: bool = typer.Option(False, "--cli", help="Launch interactive Rich terminal chat (default)."),
    web: bool = typer.Option(False, "--web", help="Launch FastAPI web chat UI with live tool inspector."),
    demo: bool = typer.Option(False, "--demo", help="Force Cross-Platform Demo Mode fixtures."),
    provider: Optional[str] = typer.Option(None, "--provider", help="Override LLM_PROVIDER (gemini or ollama)."),
    host: str = typer.Option("127.0.0.1", "--host", help="Web server bind host (used with --web)."),
    port: int = typer.Option(8000, "--port", help="Web server bind port (used with --web)."),
    inspect_all: bool = typer.Option(
        False, "--inspect-all", help="Run all discovered allow-listed hardware tools and exit."
    ),
) -> None:
    """Run the Local Linux Hardware Q&A Assistant in CLI or Web mode."""
    if cli and web:
        raise typer.BadParameter("Choose either --cli or --web, not both.")

    settings = _build_settings(provider=provider, demo=demo)
    executor = HardwareExecutor(mode=settings.hw_execution_mode, timeout=settings.hw_command_timeout)
    agent = HardwareAssistantAgent(settings=settings, executor=executor)

    if inspect_all:
        _run_inspect_all(agent)
        return

    if web:
        console.print(
            Panel.fit(
                f"Starting FastAPI Web UI at [link=http://{host}:{port}]http://{host}:{port}[/link]\n"
                f"Mode: {executor.mode_banner}\n"
                f"Provider: {settings.llm_provider}",
                title="Hardware Q&A Web Server",
                border_style="cyan",
            )
        )
        web_app = create_web_app(settings=settings, agent=agent)
        uvicorn.run(web_app, host=host, port=port, log_level="info")
        return

    _run_cli_chat(agent)


if __name__ == "__main__":
    app()
