"""Allow-listed hardware tool implementations combining executor + deterministic parsers."""

from __future__ import annotations

from typing import Any, Callable

from src.executor import (
    ALLOW_LISTED_TOOLS,
    CommandResult,
    HardwareExecutor,
    get_host_psutil_snapshot,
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


def _summarize_cmd(res: CommandResult) -> dict[str, Any]:
    return {
        "command_id": res.command_id,
        "ok": res.ok,
        "executed_argv": res.executed_argv,
        "permission_denied": res.permission_denied,
        "binary_missing": res.binary_missing,
        "error": res.error,
    }


class HardwareToolRunner:
    """Executes only allow-listed hardware tools and returns validated JSON dictionaries."""

    def __init__(self, executor: HardwareExecutor) -> None:
        self.executor = executor
        self._dispatch: dict[str, Callable[[], dict[str, Any]]] = {
            "get_cpu_info": self.get_cpu_info,
            "get_memory_topology": self.get_memory_topology,
            "get_storage_devices": self.get_storage_devices,
            "get_gpu_info": self.get_gpu_info,
            "get_system_board_bios": self.get_system_board_bios,
            "get_battery_and_thermals": self.get_battery_and_thermals,
            "get_os_network_info": self.get_os_network_info,
        }

    def execute_tool(self, tool_id: str) -> dict[str, Any]:
        """Validate tool_id against ALLOW_LISTED_TOOLS and run its handler."""
        validate_tool_id(tool_id)
        capability = self.executor.capabilities.get(tool_id)
        if capability and not capability.available:
            return {
                "tool_id": tool_id,
                "ok": False,
                "execution_mode": self.executor.mode,
                "error": capability.detail,
                "commands_executed": [],
                "data": None,
            }
        handler = self._dispatch[tool_id]
        result = handler()
        if self.executor.is_demo_mode:
            result["demo_notice"] = self.executor.mode_banner
            result["host_psutil_snapshot"] = get_host_psutil_snapshot()
        return result

    def get_available_tool_schemas(self) -> list[dict[str, str]]:
        """Return tool definitions dynamically filtered by runtime discovery."""
        schemas: list[dict[str, str]] = []
        for tool_id in self.executor.get_available_tool_ids():
            spec = ALLOW_LISTED_TOOLS[tool_id]
            cap = self.executor.capabilities[tool_id]
            desc = spec.description
            if cap.degraded and cap.missing_permissions:
                desc = f"{desc} (Note: {'; '.join(cap.missing_permissions)})"
            schemas.append({"tool_id": tool_id, "description": desc})
        return schemas

    def get_cpu_info(self) -> dict[str, Any]:
        lscpu_res = self.executor.run_command("lscpu")
        cpuinfo = self.executor.read_allow_listed_file("/proc/cpuinfo")
        parsed = parse_cpu_info(lscpu_res.stdout if lscpu_res.ok else None, cpuinfo)
        return {
            "tool_id": "get_cpu_info",
            "ok": parsed.data_source != "unavailable",
            "execution_mode": self.executor.mode,
            "commands_executed": [_summarize_cmd(lscpu_res)],
            "files_read": ["/proc/cpuinfo"] if cpuinfo else [],
            "data": parsed.model_dump(),
        }

    def get_memory_topology(self) -> dict[str, Any]:
        dmi_res = self.executor.run_command("dmidecode_memory")
        free_res = self.executor.run_command("free_bytes")
        meminfo = self.executor.read_allow_listed_file("/proc/meminfo")
        parsed = parse_memory_topology(
            dmidecode_out=dmi_res.stdout if dmi_res.ok else None,
            meminfo_out=meminfo,
            free_bytes_out=free_res.stdout if free_res.ok else None,
            dmidecode_error=dmi_res.error,
        )
        return {
            "tool_id": "get_memory_topology",
            "ok": parsed.data_source != "unavailable",
            "execution_mode": self.executor.mode,
            "commands_executed": [_summarize_cmd(dmi_res), _summarize_cmd(free_res)],
            "files_read": ["/proc/meminfo"] if meminfo else [],
            "data": parsed.model_dump(),
        }

    def get_storage_devices(self) -> dict[str, Any]:
        lsblk_res = self.executor.run_command("lsblk_json")
        df_res = self.executor.run_command("df_human")
        parsed = parse_storage_devices(
            lsblk_json_out=lsblk_res.stdout if lsblk_res.ok else None,
            df_human_out=df_res.stdout if df_res.ok else None,
        )
        return {
            "tool_id": "get_storage_devices",
            "ok": parsed.data_source != "unavailable",
            "execution_mode": self.executor.mode,
            "commands_executed": [_summarize_cmd(lsblk_res), _summarize_cmd(df_res)],
            "files_read": [],
            "data": parsed.model_dump(),
        }

    def get_gpu_info(self) -> dict[str, Any]:
        lspci_res = self.executor.run_command("lspci")
        commands = [_summarize_cmd(lspci_res)]
        nvidia_out: str | None = None
        if self.executor.discovered_binaries.get("nvidia_smi"):
            smi_res = self.executor.run_command("nvidia_smi")
            commands.append(_summarize_cmd(smi_res))
            if smi_res.ok:
                nvidia_out = smi_res.stdout
        parsed = parse_gpu_info(
            lspci_out=lspci_res.stdout if lspci_res.ok else None,
            nvidia_smi_out=nvidia_out,
        )
        return {
            "tool_id": "get_gpu_info",
            "ok": parsed.data_source != "unavailable",
            "execution_mode": self.executor.mode,
            "commands_executed": commands,
            "files_read": [],
            "data": parsed.model_dump(),
        }

    def get_system_board_bios(self) -> dict[str, Any]:
        dmi_fields = self.executor.read_dmi_id_fields()
        dmi_res = self.executor.run_command("dmidecode_bios_board")
        parsed = parse_system_board_bios(
            dmidecode_out=dmi_res.stdout if dmi_res.ok else None,
            dmi_id_fields=dmi_fields,
        )
        return {
            "tool_id": "get_system_board_bios",
            "ok": parsed.data_source != "unavailable",
            "execution_mode": self.executor.mode,
            "commands_executed": [_summarize_cmd(dmi_res)],
            "files_read": ["/sys/class/dmi/id/*"] if dmi_fields else [],
            "data": parsed.model_dump(),
        }

    def get_battery_and_thermals(self) -> dict[str, Any]:
        power_supply = self.executor.read_power_supply_sysfs()
        sensors_out: str | None = None
        commands: list[dict[str, Any]] = []
        if self.executor.discovered_binaries.get("sensors"):
            sensors_res = self.executor.run_command("sensors")
            commands.append(_summarize_cmd(sensors_res))
            if sensors_res.ok:
                sensors_out = sensors_res.stdout
        parsed = parse_battery_and_thermals(
            power_supply=power_supply,
            sensors_out=sensors_out,
        )
        return {
            "tool_id": "get_battery_and_thermals",
            "ok": parsed.data_source != "unavailable",
            "execution_mode": self.executor.mode,
            "commands_executed": commands,
            "files_read": ["/sys/class/power_supply/*"] if power_supply else [],
            "data": parsed.model_dump(),
        }

    def get_os_network_info(self) -> dict[str, Any]:
        uname_res = self.executor.run_command("uname")
        ip_res = self.executor.run_command("ip_addr_json")
        os_release = self.executor.read_allow_listed_file("/etc/os-release")
        parsed = parse_os_network_info(
            uname_out=uname_res.stdout if uname_res.ok else None,
            os_release_out=os_release,
            ip_addr_json_out=ip_res.stdout if ip_res.ok else None,
        )
        return {
            "tool_id": "get_os_network_info",
            "ok": parsed.data_source != "unavailable",
            "execution_mode": self.executor.mode,
            "commands_executed": [_summarize_cmd(uname_res), _summarize_cmd(ip_res)],
            "files_read": ["/etc/os-release"] if os_release else [],
            "data": parsed.model_dump(),
        }
