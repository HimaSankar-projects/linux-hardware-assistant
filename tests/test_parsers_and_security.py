"""Unit tests for security allow-listing, deterministic parsers, fallbacks, caching, and web API."""

from __future__ import annotations

import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException

from src.agent import HardwareAssistantAgent
from src.config import Settings
from src.executor import (
    DEMO_COMMAND_OUTPUTS,
    DEMO_DMI_ID,
    DEMO_FILE_OUTPUTS,
    DEMO_POWER_SUPPLY,
    HardwareExecutor,
    SecurityViolationError,
    validate_tool_id,
)
from src.parsers import (
    parse_battery_and_thermals,
    parse_cpu_info,
    parse_gpu_info,
    parse_memory_topology,
    parse_os_network_info,
    parse_storage_devices,
    parse_system_board_bios,
)
from src.tools.hardware import HardwareToolRunner
from src.web import create_web_app


# ---------------------------------------------------------------------------
# 1. Security & Allow-List Enforcement Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "malicious_input",
    [
        "lscpu; rm -rf /",
        "dmidecode -t memory && cat /etc/shadow",
        "ls | grep nvme",
        "$(whoami)",
        "`id`",
        "cat /etc/passwd",
        "bash -c 'uname -a'",
        "get_cpu_info; echo pwned",
        "",
        "   ",
    ],
)
def test_rejects_shell_injection_and_unknown_identifiers(malicious_input: str) -> None:
    executor = HardwareExecutor(mode="demo")
    with pytest.raises(SecurityViolationError):
        executor.run_command(malicious_input)
    with pytest.raises(SecurityViolationError):
        validate_tool_id(malicious_input)
    runner = HardwareToolRunner(executor)
    with pytest.raises(SecurityViolationError):
        runner.execute_tool(malicious_input)


def test_rejects_unlisted_file_read() -> None:
    executor = HardwareExecutor(mode="demo")
    with pytest.raises(SecurityViolationError):
        executor.read_allow_listed_file("/etc/shadow")
    with pytest.raises(SecurityViolationError):
        executor.read_allow_listed_file("/root/.ssh/id_rsa")


def test_linux_executor_uses_shell_false_and_sudo_n() -> None:
    fake_proc = subprocess.CompletedProcess(
        args=["sudo", "-n", "/usr/sbin/dmidecode", "-t", "memory"],
        returncode=0,
        stdout=DEMO_COMMAND_OUTPUTS["dmidecode_memory"],
        stderr="",
    )

    with (
        patch("src.executor.platform.system", return_value="Linux"),
        patch("src.executor.os.path.isfile", return_value=True),
        patch("src.executor.os.access", return_value=True),
        patch("src.executor.shutil.which", side_effect=lambda b: f"/usr/bin/{b}"),
        patch("src.executor.os.geteuid", return_value=1000, create=True),
        patch("src.executor.subprocess.run", return_value=fake_proc) as mock_run,
    ):
        executor = HardwareExecutor(mode="linux", timeout=5)
        res = executor.run_command("dmidecode_memory")

    assert res.ok is True
    assert res.mode == "linux"
    mock_run.assert_called_once()
    call_args, call_kwargs = mock_run.call_args
    assert call_args[0] == ["/usr/bin/sudo", "-n", "/usr/sbin/dmidecode", "-t", "memory"]
    assert call_kwargs["shell"] is False
    assert call_kwargs["timeout"] == 5


def test_linux_executor_handles_sudo_permission_denied_gracefully() -> None:
    denied_proc = subprocess.CompletedProcess(
        args=["sudo", "-n", "/usr/sbin/dmidecode", "-t", "memory"],
        returncode=1,
        stdout="",
        stderr="sudo: a password is required",
    )

    with (
        patch("src.executor.platform.system", return_value="Linux"),
        patch("src.executor.os.path.isfile", return_value=True),
        patch("src.executor.os.access", return_value=True),
        patch("src.executor.shutil.which", side_effect=lambda b: f"/usr/bin/{b}"),
        patch("src.executor.os.geteuid", return_value=1000, create=True),
        patch("src.executor.subprocess.run", return_value=denied_proc),
    ):
        executor = HardwareExecutor(mode="linux", timeout=5)
        res = executor.run_command("dmidecode_memory")

    assert res.ok is False
    assert res.permission_denied is True
    assert "password is required" in (res.error or "")


# ---------------------------------------------------------------------------
# 2. Deterministic Parsers & Graceful Non-Root Fallback Tests
# ---------------------------------------------------------------------------


def test_parse_cpu_info_lscpu_and_fallback() -> None:
    parsed = parse_cpu_info(
        DEMO_COMMAND_OUTPUTS["lscpu"],
        DEMO_FILE_OUTPUTS["/proc/cpuinfo"],
    )
    assert parsed.model_name == "13th Gen Intel(R) Core(TM) i7-13700H"
    assert parsed.architecture == "x86_64"
    assert parsed.physical_cores == 14
    assert parsed.logical_threads == 20
    assert parsed.max_mhz == 5000.0
    assert parsed.virtualization == "VT-x"
    assert parsed.caches["L3"] == "24 MiB (1 instance)"
    assert "avx2" in parsed.flags_highlight

    # Fallback when lscpu is missing
    fallback = parse_cpu_info(None, DEMO_FILE_OUTPUTS["/proc/cpuinfo"])
    assert fallback.model_name == "13th Gen Intel(R) Core(TM) i7-13700H"
    assert fallback.physical_cores == 14
    assert "VT-x" in fallback.virtualization


def test_parse_memory_topology_dmidecode_and_nonroot_fallback() -> None:
    full = parse_memory_topology(
        dmidecode_out=DEMO_COMMAND_OUTPUTS["dmidecode_memory"],
        meminfo_out=DEMO_FILE_OUTPUTS["/proc/meminfo"],
        free_bytes_out=DEMO_COMMAND_OUTPUTS["free_bytes"],
    )
    assert full.max_supported_capacity_gb == 64.0
    assert full.total_physical_slots == 2
    assert full.used_slots == 1
    assert full.free_slots == 1
    assert len(full.slots) == 2
    assert full.slots[0].populated is True
    assert full.slots[0].memory_type == "DDR5"
    assert full.slots[0].speed_mts == 5200
    assert full.slots[1].populated is False
    assert full.limitations == []

    # Non-root fallback when dmidecode is denied
    degraded = parse_memory_topology(
        dmidecode_out=None,
        meminfo_out=DEMO_FILE_OUTPUTS["/proc/meminfo"],
        free_bytes_out=DEMO_COMMAND_OUTPUTS["free_bytes"],
        dmidecode_error="sudo: a password is required",
    )
    assert degraded.total_installed_gb is not None and degraded.total_installed_gb > 15.0
    assert degraded.available_gb is not None and degraded.available_gb > 9.0
    assert degraded.max_supported_capacity_gb == "Unknown"
    assert degraded.total_physical_slots == "Unknown"
    assert degraded.used_slots == "Unknown"
    assert degraded.free_slots == "Unknown"
    assert degraded.limitations
    assert "setup_sudoers.sh" in (degraded.suggested_command or "")


def test_parse_storage_devices_lsblk_and_df() -> None:
    sample_lsblk = """
    {
      "blockdevices": [
        {
          "name": "nvme0n1", "size": "953.9G", "type": "disk", "mountpoint": null,
          "model": "Samsung SSD 990 PRO 1TB", "rota": false, "tran": "nvme",
          "children": [
            {"name": "nvme0n1p1", "size": "512M", "type": "part", "mountpoint": "/boot/efi"},
            {"name": "nvme0n1p2", "size": "953.4G", "type": "crypt", "mountpoint": null,
             "children": [{"name": "vg0-root", "size": "953.4G", "type": "lvm", "mountpoint": "/"}]}
          ]
        },
        {
          "name": "sda", "size": "1.8T", "type": "disk", "mountpoint": null,
          "model": "ST2000LM015", "rota": true, "tran": "sata"
        },
        {"name": "loop0", "size": "64M", "type": "loop", "mountpoint": "/snap/core"}
      ]
    }
    """
    parsed = parse_storage_devices(sample_lsblk, DEMO_COMMAND_OUTPUTS["df_human"])
    assert parsed.total_physical_disks == 2
    assert parsed.disks[0].media_type == "NVMe SSD"
    assert any(p.mountpoint == "/" for p in parsed.disks[0].partitions)
    assert parsed.disks[1].media_type == "HDD"
    assert len(parsed.filesystems) == 3


def test_parse_gpu_info_with_and_without_nvidia_smi() -> None:
    dual = parse_gpu_info(DEMO_COMMAND_OUTPUTS["lspci"], DEMO_COMMAND_OUTPUTS["nvidia_smi"])
    assert len(dual.gpus) == 2
    assert dual.gpus[0].vendor == "Intel"
    assert dual.gpus[1].vendor == "NVIDIA"
    assert dual.gpus[1].vram_total_mb == 8188
    assert dual.gpus[1].driver_version == "550.90.07"

    igpu_only = parse_gpu_info(
        "00:02.0 VGA compatible controller [0300]: Intel Corporation Alder Lake-P Integrated Graphics Controller [8086:46a6] (rev 0c)\n",
        None,
    )
    assert len(igpu_only.gpus) == 1
    assert isinstance(igpu_only.gpus[0].vram_total_mb, str)
    assert "Unknown" in igpu_only.gpus[0].vram_total_mb


def test_parse_system_board_bios_and_battery_and_os_network() -> None:
    board = parse_system_board_bios(DEMO_COMMAND_OUTPUTS["dmidecode_bios_board"], DEMO_DMI_ID)
    assert board.system_vendor == "LENOVO"
    assert board.product_version == "ThinkPad P16s Gen 2"
    assert board.bios_version == "N3QET45W (1.45 )"

    bat = parse_battery_and_thermals(DEMO_POWER_SUPPLY, DEMO_COMMAND_OUTPUTS["sensors"])
    assert len(bat.batteries) == 1
    assert bat.batteries[0].health_percent == 88.3
    assert bat.batteries[0].cycle_count == 142
    assert bat.ac_online is False
    assert any(t.temperature_c == 54.0 for t in bat.thermals)
    assert any(t.fan_rpm == 2400 for t in bat.thermals)

    os_net = parse_os_network_info(
        DEMO_COMMAND_OUTPUTS["uname"],
        DEMO_FILE_OUTPUTS["/etc/os-release"],
        DEMO_COMMAND_OUTPUTS["ip_addr_json"],
    )
    assert os_net.os_name == "Ubuntu 24.04.1 LTS"
    assert os_net.kernel_release == "6.8.0-45-generic"
    assert len(os_net.interfaces) == 3
    assert os_net.interfaces[1].ipv4_addresses == ["192.168.1.42/24"]


# ---------------------------------------------------------------------------
# 3. Dynamic Discovery, Cross-Platform Demo Mode, Caching & Web API Tests
# ---------------------------------------------------------------------------


def test_cross_platform_demo_mode_auto_activates_on_windows() -> None:
    with patch("src.executor.platform.system", return_value="Windows"):
        executor = HardwareExecutor(mode="auto")
    assert executor.is_demo_mode is True
    assert "DEMO / CROSS-PLATFORM FALLBACK MODE" in executor.mode_banner
    assert len(executor.get_available_tool_ids()) == 7


def test_dynamic_discovery_filters_missing_tools_on_linux() -> None:
    with (
        patch("src.executor.platform.system", return_value="Linux"),
        patch("src.executor.os.path.isfile", return_value=False),
        patch("src.executor.os.path.exists", return_value=False),
        patch("src.executor.shutil.which", side_effect=lambda b: "/usr/bin/lscpu" if b == "lscpu" else None),
    ):
        executor = HardwareExecutor(mode="linux")

    available = executor.get_available_tool_ids()
    assert "get_cpu_info" in available
    assert "get_storage_devices" not in available
    assert "get_gpu_info" not in available


def test_agent_hardware_cache_prevents_redundant_syscalls() -> None:
    settings = Settings(llm_provider="gemini", gemini_api_key="test-key", hw_execution_mode="demo")
    executor = HardwareExecutor(mode="demo")
    agent = HardwareAssistantAgent(settings=settings, executor=executor)

    with patch.object(agent.tool_runner, "execute_tool", wraps=agent.tool_runner.execute_tool) as spy_exec:
        first = agent.run_tool_with_cache("get_memory_topology")
        second = agent.run_tool_with_cache("get_memory_topology")
        forced = agent.run_tool_with_cache("get_memory_topology", force_refresh=True)

    assert first.cache_hit is False
    assert second.cache_hit is True
    assert forced.cache_hit is False
    assert spy_exec.call_count == 2


def test_agent_gemini_tool_calling_loop_end_to_end() -> None:
    settings = Settings(llm_provider="gemini", gemini_api_key="test-key", hw_execution_mode="demo")
    executor = HardwareExecutor(mode="demo")

    fc = SimpleNamespace(name="get_memory_topology", args={}, id="call-1")
    resp_turn1 = SimpleNamespace(
        candidates=[SimpleNamespace(content=SimpleNamespace(role="model", parts=[]))],
        function_calls=[fc],
        text=None,
    )
    resp_turn2 = SimpleNamespace(
        candidates=[SimpleNamespace(content=SimpleNamespace(role="model", parts=[]))],
        function_calls=[],
        text="You have 16 GB DDR5-5200 installed in 1 of 2 slots, with 64 GB maximum supported capacity.",
    )
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [resp_turn1, resp_turn2]

    agent = HardwareAssistantAgent(settings=settings, executor=executor, gemini_client=mock_client)
    reply = agent.ask("Can I upgrade my RAM?")

    assert "64 GB" in reply.answer
    assert len(reply.tool_traces) == 1
    assert reply.tool_traces[0].tool_id == "get_memory_topology"
    assert "get_memory_topology" in reply.cached_tools


def test_web_api_endpoints_and_security_block() -> None:
    settings = Settings(llm_provider="gemini", gemini_api_key="test-key", hw_execution_mode="demo")
    app = create_web_app(settings=settings)
    routes = {route.path: route.endpoint for route in app.routes if hasattr(route, "endpoint")}

    home = routes["/"]()
    assert home.status_code == 200
    assert "Executed Tools" in home.body.decode("utf-8")

    status = routes["/api/status"]()
    assert status["execution_mode"] == "demo"
    assert len(status["available_tools"]) == 7

    inspect_ok = routes["/api/inspect/{tool_id}"]("get_cpu_info")
    assert inspect_ok["trace"]["result"]["data"]["physical_cores"] == 14

    with pytest.raises(HTTPException) as exc_info:
        routes["/api/inspect/{tool_id}"]("lscpu;whoami")
    assert exc_info.value.status_code == 403

    reset = routes["/api/reset"]()
    assert reset == {"ok": True, "cached_tools": []}

    health = routes["/health"]()
    assert health["status"] == "ok"


def test_asgi_entrypoint_app_main_imports_cleanly() -> None:
    from app.main import app as asgi_app

    route_paths = {route.path for route in asgi_app.routes}
    assert "/health" in route_paths
    assert "/api/chat" in route_paths
    assert "/api/status" in route_paths
