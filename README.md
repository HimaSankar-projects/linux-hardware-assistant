# Local Linux Hardware Q&A Assistant

A production-grade, deterministic conversational assistant that answers natural-language questions about a Linux laptop's hardware specifications and upgradeability—without letting an LLM guess specs or execute arbitrary shell commands.

## Architecture Overview

```text
+-----------------------+      +--------------------------------------------+
|   Rich/Typer CLI      |      |  FastAPI Single-Page Web Chat UI           |
|   (`--cli`)           |      |  (`--web`) + Live Tool & JSON Inspector    |
+-----------+-----------+      +---------------------+----------------------+
            |                                        |
            +-------------------+--------------------+
                                |
                                v
               +----------------+----------------+
               |   HardwareAssistantAgent        |
               |   - Gemini 2.5 Flash / Ollama   |
               |   - Strict Grounding Prompt     |
               |   - Multi-Turn Memory & Cache   |
               +----------------+----------------+
                                |  (Tool IDs ONLY from ALLOW_LISTED_TOOLS)
                                v
               +----------------+----------------+
               |   HardwareToolRunner            |
               |   - src/tools/hardware.py       |
               |   - src/parsers.py (Pydantic)   |
               +----------------+----------------+
                                |  (Command IDs ONLY from ALLOW_LISTED_COMMANDS)
                                v
               +----------------+----------------+
               |   HardwareExecutor              |
               |   - subprocess.run(shell=False) |
               |   - timeout <= 5s               |
               |   - sudo -n dmidecode +         |
               |     non-root & OS fallbacks     |
               +---------------------------------+
```

## Security Model

1. **Strict Allow-List (`ALLOW_LISTED_TOOLS` & `ALLOW_LISTED_COMMANDS`)**:
   - The LLM can never emit bash strings, flags, or file paths. It only selects pre-defined tool IDs (`get_cpu_info`, `get_memory_topology`, `get_storage_devices`, `get_gpu_info`, `get_system_board_bios`, `get_battery_and_thermals`, `get_os_network_info`).
   - All command IDs and tool IDs are validated against `SHELL_INJECTION_PATTERN` and explicit static registries (`SecurityViolationError` on violation).
2. **Zero Subshell Execution (`shell=False`, `timeout=5`)**:
   - Every command executes via `subprocess.run(argv, shell=False, timeout=5)` using static binary/argument tuples resolved via `shutil.which()` or canonical `/usr/sbin/` paths.
   - Read-only sysfs/procfs reads (`/proc/cpuinfo`, `/proc/meminfo`, `/etc/os-release`, `/sys/class/dmi/id/*`, `/sys/class/power_supply/*`) are read directly in Python against strict attribute allow-lists.
3. **Scoped Non-Interactive Privilege Escalation & Graceful Fallbacks**:
   - `dmidecode -t memory` and `dmidecode -t baseboard,bios` run via `sudo -n /usr/sbin/dmidecode ...`.
   - If `sudo` or `dmidecode` is unavailable/unprivileged, the tool automatically falls back to `/proc/meminfo` + `free -b` or `/sys/class/dmi/id/*`, marks unobtainable fields (such as max RAM or DIMM slots) as `"Unknown"`, and tells the user the exact setup command needed.
4. **Dynamic Tool Discovery**:
   - At startup, `HardwareExecutor.refresh_discovery()` inspects installed binaries with `shutil.which()` and exposes only supported tools to the LLM.
5. **Cross-Platform Demo Mode**:
   - On Windows or macOS (`HW_EXECUTION_MODE=auto`), or with `--demo`, `[DEMO / CROSS-PLATFORM FALLBACK MODE]` activates automatically, feeding realistic Linux CLI fixtures through the real deterministic parsers alongside a live `psutil` host snapshot.

## Project Structure

```text
.
├── .env.example
├── README.md
├── requirements.txt
├── app/
│   ├── __init__.py
│   └── main.py                   # Render / Uvicorn ASGI entrypoint (`app.main:app`)
├── scripts/
│   └── setup_sudoers.sh          # Configures /etc/sudoers.d/hw-assistant for dmidecode
├── src/
│   ├── __init__.py
│   ├── agent.py                  # Gemini / Ollama tool-calling loop, grounding prompt, JSON cache
│   ├── config.py                 # Pydantic-settings environment loader
│   ├── executor.py               # Allow-listed command runner (shell=False), discovery, OS fallback
│   ├── main.py                   # Typer + Rich CLI (--cli) & FastAPI launcher (--web)
│   ├── parsers.py                # Deterministic regex/JSON parsers & Pydantic schemas
│   ├── static/
│   │   └── index.html            # Single-page chat UI + Live Executed Tools & Raw JSON Inspector
│   ├── tools/
│   │   ├── __init__.py
│   │   └── hardware.py           # HardwareToolRunner uniting executor + parsers
│   └── web.py                    # FastAPI server endpoints (/api/chat, /api/inspect, /api/status)
└── tests/
    └── test_parsers_and_security.py
```

## Setup & Installation

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
cp .env.example .env
```

Configure `.env`:
- **Primary (Google Gemini)**: set `LLM_PROVIDER=gemini` and `GEMINI_API_KEY=...` (uses `gemini-2.5-flash` by default).
- **Local Offline (Ollama)**: set `LLM_PROVIDER=ollama`, `OLLAMA_BASE_URL=http://localhost:11434`, and `OLLAMA_MODEL=qwen2.5:7b-instruct` (or `llama3.2:3b-instruct`).

### Optional: Enable Scoped Passwordless `dmidecode` on Linux

To allow non-root inspection of physical RAM slots, DDR speeds, and maximum motherboard RAM capacity without granting broad root access:

```bash
chmod +x scripts/setup_sudoers.sh
sudo ./scripts/setup_sudoers.sh
```

This creates `/etc/sudoers.d/hw-assistant` (mode `0440`, validated with `visudo -c`) permitting passwordless `dmidecode` **only** for `-t memory`, `-t bios`, and `-t baseboard,bios`.

## Running the Assistant

### 1. Interactive CLI / TUI Mode
```bash
python -m src.main --cli
# Force demo mode on any OS:
python -m src.main --cli --demo
# Override provider:
python -m src.main --cli --provider ollama
```

### 2. FastAPI Web Chat UI (with Live Tool & JSON Inspector)
```bash
python -m src.main --web --port 8000
```
Or launch directly via Uvicorn (e.g., for Render deployment):
```bash
uvicorn app.main:app --host 0.0.0.0 --port 10000
```
Then open `http://127.0.0.1:8000` (or port `10000`) in your browser.

### 3. Direct Hardware Snapshot (No LLM Key Required)
```bash
python -m src.main --inspect-all
```

## Running Tests

```bash
pytest -v
```
