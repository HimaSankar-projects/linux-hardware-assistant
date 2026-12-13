"""Strict allow-listed command executor, OS detector, and cross-platform fallback."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import psutil

MAX_COMMAND_TIMEOUT_SECONDS = 5

SHELL_INJECTION_PATTERN = re.compile(r"[;&|`$><\n\r\\]")


class SecurityViolationError(ValueError):
    """Raised when a caller attempts to run an unapproved command, tool, or path."""


@dataclass(frozen=True)
class AllowListedCommand:
    """Immutable definition of an allow-listed read-only system command."""

    command_id: str
    binary: str
    args: tuple[str, ...]
    requires_sudo: bool = False
    preferred_paths: tuple[str, ...] = ()
    description: str = ""


@dataclass(frozen=True)
class AllowListedToolSpec:
    """Metadata and capability requirements for a high-level hardware inspection tool."""

    tool_id: str
    description: str
    primary_commands: tuple[str, ...] = ()
    fallback_commands: tuple[str, ...] = ()
    sysfs_or_proc_paths: tuple[str, ...] = ()
    cacheable: bool = True


# Explicit static command allow-list. No LLM-supplied arguments or shell strings are ever permitted.
ALLOW_LISTED_COMMANDS: dict[str, AllowListedCommand] = {
    "lscpu": AllowListedCommand(
        command_id="lscpu",
        binary="lscpu",
        args=(),
        description="Read CPU architecture, cores, threads, clocks, and caches.",
    ),
    "dmidecode_memory": AllowListedCommand(
        command_id="dmidecode_memory",
        binary="dmidecode",
        args=("-t", "memory"),
        requires_sudo=True,
        preferred_paths=("/usr/sbin/dmidecode", "/sbin/dmidecode"),
        description="Read SMBIOS physical memory array, max capacity, and DIMM slots.",
    ),
    "dmidecode_bios_board": AllowListedCommand(
        command_id="dmidecode_bios_board",
        binary="dmidecode",
        args=("-t", "baseboard,bios"),
        requires_sudo=True,
        preferred_paths=("/usr/sbin/dmidecode", "/sbin/dmidecode"),
        description="Read SMBIOS baseboard and BIOS vendor/version/date details.",
    ),
    "free_bytes": AllowListedCommand(
        command_id="free_bytes",
        binary="free",
        args=("-b",),
        description="Read installed and available RAM in bytes.",
    ),
    "lsblk_json": AllowListedCommand(
        command_id="lsblk_json",
        binary="lsblk",
        args=("-J", "-o", "NAME,SIZE,TYPE,MOUNTPOINT,MODEL,ROTA,TRAN"),
        description="Read block devices, partitions, transport, and mountpoints as JSON.",
    ),
    "df_human": AllowListedCommand(
        command_id="df_human",
        binary="df",
        args=("-h", "-P"),
        description="Read mounted filesystem capacity and free space.",
    ),
    "lspci": AllowListedCommand(
        command_id="lspci",
        binary="lspci",
        args=("-nn",),
        description="Enumerate PCI devices including VGA/3D/Display controllers.",
    ),
    "nvidia_smi": AllowListedCommand(
        command_id="nvidia_smi",
        binary="nvidia-smi",
        args=(
            "--query-gpu=name,memory.total,memory.used,memory.free,driver_version,temperature.gpu",
            "--format=csv,noheader,nounits",
        ),
        description="Read NVIDIA discrete GPU VRAM, driver, and temperature.",
    ),
    "sensors": AllowListedCommand(
        command_id="sensors",
        binary="sensors",
        args=(),
        description="Read lm-sensors thermal and fan readings.",
    ),
    "uname": AllowListedCommand(
        command_id="uname",
        binary="uname",
        args=("-srmo",),
        description="Read Linux kernel name, release, machine arch, and OS.",
    ),
    "ip_addr_json": AllowListedCommand(
        command_id="ip_addr_json",
        binary="ip",
        args=("-j", "addr"),
        description="Read network interfaces and IP addresses as JSON.",
    ),
}


# Explicit high-level tool ID allow-list exposed to the LLM orchestrator.
ALLOW_LISTED_TOOLS: dict[str, AllowListedToolSpec] = {
    "get_cpu_info": AllowListedToolSpec(
        tool_id="get_cpu_info",
        description=(
            "Inspect CPU model, architecture, physical cores, logical threads, "
            "base/max clock speed (MHz), virtualization support, and L1/L2/L3 caches."
        ),
        primary_commands=("lscpu",),
        sysfs_or_proc_paths=("/proc/cpuinfo",),
    ),
    "get_memory_topology": AllowListedToolSpec(
        tool_id="get_memory_topology",
        description=(
            "Inspect total installed RAM, available RAM, physical DIMM slots (used vs free), "
            "DDR4/DDR5 speeds, form factor, and maximum motherboard-supported RAM capacity."
        ),
        primary_commands=("dmidecode_memory", "free_bytes"),
        fallback_commands=("free_bytes",),
        sysfs_or_proc_paths=("/proc/meminfo",),
    ),
    "get_storage_devices": AllowListedToolSpec(
        tool_id="get_storage_devices",
        description=(
            "Inspect physical disks (NVMe/SSD/HDD), models, partitions, capacities, "
            "mountpoints, and filesystem free/used space."
        ),
        primary_commands=("lsblk_json", "df_human"),
        fallback_commands=("df_human",),
    ),
    "get_gpu_info": AllowListedToolSpec(
        tool_id="get_gpu_info",
        description=(
            "Inspect integrated and discrete GPUs (Intel/AMD/NVIDIA), PCI IDs, "
            "VRAM capacity, driver version, and GPU temperature."
        ),
        primary_commands=("lspci", "nvidia_smi"),
        fallback_commands=("lspci",),
    ),
    "get_system_board_bios": AllowListedToolSpec(
        tool_id="get_system_board_bios",
        description=(
            "Inspect system manufacturer, laptop model/product name, motherboard, "
            "and BIOS/UEFI vendor, version, and release date."
        ),
        primary_commands=("dmidecode_bios_board",),
        sysfs_or_proc_paths=("/sys/class/dmi/id",),
    ),
    "get_battery_and_thermals": AllowListedToolSpec(
        tool_id="get_battery_and_thermals",
        description=(
            "Inspect laptop battery health percentage, design vs full capacity, "
            "charge status, cycle count, AC power state, and hardware thermal sensors."
        ),
        primary_commands=("sensors",),
        sysfs_or_proc_paths=("/sys/class/power_supply",),
        cacheable=True,
    ),
    "get_os_network_info": AllowListedToolSpec(
        tool_id="get_os_network_info",
        description=(
            "Inspect Linux distribution, kernel version, hostname, and active network "
            "interfaces (Wi-Fi/Ethernet/loopback) with MAC and IP addresses."
        ),
        primary_commands=("uname", "ip_addr_json"),
        fallback_commands=("uname",),
        sysfs_or_proc_paths=("/etc/os-release",),
    ),
}


ALLOW_LISTED_PROC_FILES: frozenset[str] = frozenset(
    {
        "/proc/cpuinfo",
        "/proc/meminfo",
        "/etc/os-release",
    }
)

ALLOW_LISTED_DMI_ATTRS: frozenset[str] = frozenset(
    {
        "sys_vendor",
        "product_name",
        "product_version",
        "product_family",
        "board_vendor",
        "board_name",
        "board_version",
        "bios_vendor",
        "bios_version",
        "bios_date",
        "chassis_type",
    }
)

ALLOW_LISTED_POWER_ATTRS: frozenset[str] = frozenset(
    {
        "type",
        "status",
        "capacity",
        "energy_full",
        "energy_full_design",
        "energy_now",
        "charge_full",
        "charge_full_design",
        "charge_now",
        "voltage_now",
        "power_now",
        "cycle_count",
        "manufacturer",
        "model_name",
        "technology",
        "online",
    }
)


# Realistic Linux demo fixtures used when running on Windows/macOS or when HW_EXECUTION_MODE=demo.
# These pass through the exact same deterministic parsers as live Linux outputs.
DEMO_COMMAND_OUTPUTS: dict[str, str] = {
    "lscpu": (
        "Architecture:                         x86_64\n"
        "CPU op-mode(s):                       32-bit, 64-bit\n"
        "Address sizes:                        46 bits physical, 48 bits virtual\n"
        "Byte Order:                           Little Endian\n"
        "CPU(s):                               20\n"
        "On-line CPU(s) list:                  0-19\n"
        "Vendor ID:                            GenuineIntel\n"
        "Model name:                           13th Gen Intel(R) Core(TM) i7-13700H\n"
        "CPU family:                           6\n"
        "Model:                                186\n"
        "Thread(s) per core:                   2\n"
        "Core(s) per socket:                   14\n"
        "Socket(s):                            1\n"
        "CPU max MHz:                          5000.0000\n"
        "CPU min MHz:                          400.0000\n"
        "Virtualization:                       VT-x\n"
        "L1d cache:                            544 KiB (14 instances)\n"
        "L1i cache:                            704 KiB (14 instances)\n"
        "L2 cache:                             11.5 MiB (9 instances)\n"
        "L3 cache:                             24 MiB (1 instance)\n"
    ),
    "dmidecode_memory": (
        "# dmidecode 3.5\n"
        "Getting SMBIOS data from sysfs.\n"
        "SMBIOS 3.5.0 present.\n\n"
        "Handle 0x0010, DMI type 16, 23 bytes\n"
        "Physical Memory Array\n"
        "\tLocation: System Board Or Motherboard\n"
        "\tUse: System Memory\n"
        "\tError Correction Type: None\n"
        "\tMaximum Capacity: 64 GB\n"
        "\tError Information Handle: Not Provided\n"
        "\tNumber Of Devices: 2\n\n"
        "Handle 0x0011, DMI type 17, 92 bytes\n"
        "Memory Device\n"
        "\tArray Handle: 0x0010\n"
        "\tTotal Width: 64 bits\n"
        "\tData Width: 64 bits\n"
        "\tSize: 16 GB\n"
        "\tForm Factor: SODIMM\n"
        "\tLocator: DIMM A\n"
        "\tBank Locator: BANK 0\n"
        "\tType: DDR5\n"
        "\tSpeed: 5200 MT/s\n"
        "\tManufacturer: SK Hynix\n"
        "\tConfigured Memory Speed: 5200 MT/s\n\n"
        "Handle 0x0012, DMI type 17, 92 bytes\n"
        "Memory Device\n"
        "\tArray Handle: 0x0010\n"
        "\tTotal Width: Unknown\n"
        "\tData Width: Unknown\n"
        "\tSize: No Module Installed\n"
        "\tForm Factor: Unknown\n"
        "\tLocator: DIMM B\n"
        "\tBank Locator: BANK 1\n"
        "\tType: Unknown\n"
        "\tSpeed: Unknown\n"
        "\tManufacturer: Not Specified\n"
    ),
    "dmidecode_bios_board": (
        "# dmidecode 3.5\n"
        "Getting SMBIOS data from sysfs.\n"
        "SMBIOS 3.5.0 present.\n\n"
        "Handle 0x0000, DMI type 0, 26 bytes\n"
        "BIOS Information\n"
        "\tVendor: LENOVO\n"
        "\tVersion: N3QET45W (1.45 )\n"
        "\tRelease Date: 06/14/2024\n"
        "\tROM Size: 32 MB\n\n"
        "Handle 0x0002, DMI type 2, 15 bytes\n"
        "Base Board Information\n"
        "\tManufacturer: LENOVO\n"
        "\tProduct Name: 21HKCTO1WW\n"
        "\tVersion: SDK0T76461 WIN\n"
    ),
    "free_bytes": (
        "               total        used        free      shared  buff/cache   available\n"
        "Mem:     16826548224  6412345344  4812398592   412344320  5601804288  9876543232\n"
        "Swap:     8589934592           0  8589934592\n"
    ),
    "lsblk_json": (
        '{\n'
        '  "blockdevices": [\n'
        '    {\n'
        '      "name": "nvme0n1",\n'
        '      "size": "953.9G",\n'
        '      "type": "disk",\n'
        '      "mountpoint": null,\n'
        '      "model": "Samsung SSD 990 PRO 1TB",\n'
        '      "rota": false,\n'
        '      "tran": "nvme",\n'
        '      "children": [\n'
        '        {"name": "nvme0n1p1", "size": "512M", "type": "part", "mountpoint": "/boot/efi", "model": null, "rota": false, "tran": null},\n'
        '        {"name": "nvme0n1p2", "size": "120G", "type": "part", "mountpoint": "/", "model": null, "rota": false, "tran": null},\n'
        '        {"name": "nvme0n1p3", "size": "833.4G", "type": "part", "mountpoint": "/home", "model": null, "rota": false, "tran": null}\n'
        '      ]\n'
        '    }\n'
        '  ]\n'
        '}\n'
    ),
    "df_human": (
        "Filesystem      Size  Used Avail Use% Mounted on\n"
        "/dev/nvme0n1p2  118G   42G   70G  38% /\n"
        "/dev/nvme0n1p3  819G  312G  466G  41% /home\n"
        "/dev/nvme0n1p1  511M   19M  493M   4% /boot/efi\n"
    ),
    "lspci": (
        "00:00.0 Host bridge [0600]: Intel Corporation Raptor Lake-P 6p+8e cores Host Bridge [8086:a706] (rev 01)\n"
        "00:02.0 VGA compatible controller [0300]: Intel Corporation Raptor Lake-P [Iris Xe Graphics] [8086:a7a0] (rev 04)\n"
        "01:00.0 3D controller [0302]: NVIDIA Corporation AD107M [GeForce RTX 4060 Max-Q / Mobile] [10de:28e0] (rev a1)\n"
        "04:00.0 Non-Volatile memory controller [0108]: Samsung Electronics Co Ltd NVMe SSD Controller PM9A3/990 PRO [144d:a80c]\n"
        "00:14.3 Network controller [0280]: Intel Corporation Raptor Lake PCH CNVi WiFi [8086:51f1] (rev 01)\n"
    ),
    "nvidia_smi": "NVIDIA GeForce RTX 4060 Laptop GPU, 8188, 412, 7776, 550.90.07, 46\n",
    "sensors": (
        "coretemp-isa-0000\n"
        "Adapter: ISA adapter\n"
        "Package id 0:  +54.0°C  (high = +100.0°C, crit = +100.0°C)\n"
        "Core 0:        +51.0°C  (high = +100.0°C, crit = +100.0°C)\n"
        "Core 4:        +49.0°C  (high = +100.0°C, crit = +100.0°C)\n\n"
        "nvme-pci-0400\n"
        "Adapter: PCI adapter\n"
        "Composite:    +39.9°C  (low  =  -5.2°C, high = +83.8°C, crit = +87.8°C)\n\n"
        "thinkpad-isa-0000\n"
        "Adapter: ISA adapter\n"
        "fan1:        2400 RPM\n"
    ),
    "uname": "Linux 6.8.0-45-generic x86_64 GNU/Linux\n",
    "ip_addr_json": (
        '[{"ifname":"lo","operstate":"UNKNOWN","address":"00:00:00:00:00:00","addr_info":[{"family":"inet","local":"127.0.0.1","prefixlen":8}]},'
        '{"ifname":"wlp0s20f3","operstate":"UP","address":"a4:cf:12:9b:44:10","addr_info":[{"family":"inet","local":"192.168.1.42","prefixlen":24}]},'
        '{"ifname":"enp0s31f6","operstate":"DOWN","address":"3c:2c:30:7a:11:08","addr_info":[]}]'
    ),
}

DEMO_FILE_OUTPUTS: dict[str, str] = {
    "/proc/cpuinfo": (
        "processor\t: 0\n"
        "vendor_id\t: GenuineIntel\n"
        "model name\t: 13th Gen Intel(R) Core(TM) i7-13700H\n"
        "cpu MHz\t\t: 2400.000\n"
        "cache size\t: 24576 KB\n"
        "cpu cores\t: 14\n"
        "flags\t\t: fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 vmx avx avx2\n"
    ),
    "/proc/meminfo": (
        "MemTotal:       16432176 kB\n"
        "MemFree:         4699608 kB\n"
        "MemAvailable:    9645060 kB\n"
        "Buffers:          312400 kB\n"
        "Cached:          5158112 kB\n"
        "SwapTotal:       8388608 kB\n"
        "SwapFree:        8388608 kB\n"
    ),
    "/etc/os-release": (
        'PRETTY_NAME="Ubuntu 24.04.1 LTS"\n'
        'NAME="Ubuntu"\n'
        'VERSION_ID="24.04"\n'
        'ID=ubuntu\n'
    ),
}

DEMO_DMI_ID: dict[str, str] = {
    "sys_vendor": "LENOVO",
    "product_name": "21HKCTO1WW",
    "product_version": "ThinkPad P16s Gen 2",
    "product_family": "ThinkPad P16s Gen 2",
    "board_vendor": "LENOVO",
    "board_name": "21HKCTO1WW",
    "board_version": "SDK0T76461 WIN",
    "bios_vendor": "LENOVO",
    "bios_version": "N3QET45W (1.45 )",
    "bios_date": "06/14/2024",
    "chassis_type": "10",
}

DEMO_POWER_SUPPLY: dict[str, dict[str, str]] = {
    "BAT0": {
        "type": "Battery",
        "status": "Discharging",
        "capacity": "84",
        "energy_full": "50310000",
        "energy_full_design": "57000000",
        "energy_now": "42260000",
        "voltage_now": "15420000",
        "power_now": "11200000",
        "cycle_count": "142",
        "manufacturer": "LGC",
        "model_name": "5B10W51864",
        "technology": "Li-poly",
    },
    "AC": {
        "type": "Mains",
        "online": "0",
    },
}


@dataclass
class CommandResult:
    """Result from executing an allow-listed command or reading an allow-listed path."""

    command_id: str
    ok: bool
    stdout: str = ""
    stderr: str = ""
    returncode: int | None = None
    mode: Literal["linux", "demo"] = "linux"
    executed_argv: list[str] = field(default_factory=list)
    permission_denied: bool = False
    binary_missing: bool = False
    error: str | None = None


@dataclass
class ToolCapability:
    """Runtime availability metadata discovered at startup."""

    tool_id: str
    available: bool
    mode: Literal["linux", "demo"]
    detail: str
    degraded: bool = False
    missing_permissions: list[str] = field(default_factory=list)


def validate_identifier_no_injection(identifier: str, kind: str = "identifier") -> str:
    """Reject empty strings or any shell metacharacters."""
    if not isinstance(identifier, str) or not identifier.strip():
        raise SecurityViolationError(f"Empty {kind} is not allowed.")
    cleaned = identifier.strip()
    if SHELL_INJECTION_PATTERN.search(cleaned) or " " in cleaned:
        raise SecurityViolationError(
            f"Security violation: {kind} '{identifier}' contains forbidden characters or whitespace."
        )
    return cleaned


def validate_tool_id(tool_id: str) -> AllowListedToolSpec:
    """Validate that tool_id is strictly in ALLOW_LISTED_TOOLS."""
    cleaned = validate_identifier_no_injection(tool_id, kind="tool_id")
    if cleaned not in ALLOW_LISTED_TOOLS:
        raise SecurityViolationError(
            f"Security violation: tool '{tool_id}' is not in ALLOW_LISTED_TOOLS."
        )
    return ALLOW_LISTED_TOOLS[cleaned]


def get_host_psutil_snapshot() -> dict[str, Any]:
    """Read safe cross-platform host metrics via psutil/platform for demo diagnostics."""
    mem = psutil.virtual_memory()
    disk = psutil.disk_usage(os.path.abspath(os.sep))
    battery = None
    if hasattr(psutil, "sensors_battery"):
        try:
            battery = psutil.sensors_battery()
        except Exception:
            battery = None
    return {
        "host_os": platform.system(),
        "host_release": platform.release(),
        "host_machine": platform.machine(),
        "host_processor": platform.processor() or "Unknown",
        "host_physical_cores": psutil.cpu_count(logical=False),
        "host_logical_cpus": psutil.cpu_count(logical=True),
        "host_ram_total_gb": round(mem.total / (1024**3), 2),
        "host_ram_available_gb": round(mem.available / (1024**3), 2),
        "host_root_disk_total_gb": round(disk.total / (1024**3), 2),
        "host_root_disk_free_gb": round(disk.free / (1024**3), 2),
        "host_battery_percent": round(battery.percent, 1) if battery else None,
        "host_power_plugged": battery.power_plugged if battery else None,
    }


class HardwareExecutor:
    """Secure allow-listed command and sysfs/procfs executor with OS fallback."""

    def __init__(self, mode: Literal["auto", "linux", "demo"] = "auto", timeout: int = 5) -> None:
        self.requested_mode = mode
        self.timeout = max(1, min(int(timeout), MAX_COMMAND_TIMEOUT_SECONDS))
        self.host_os = platform.system()
        self.mode: Literal["linux", "demo"] = self._resolve_mode(mode)
        self.discovered_binaries: dict[str, str | None] = {}
        self.sudo_available: bool = False
        self.capabilities: dict[str, ToolCapability] = {}
        self.refresh_discovery()

    def _resolve_mode(self, requested: str) -> Literal["linux", "demo"]:
        if requested == "demo":
            return "demo"
        if requested == "linux":
            return "linux"
        return "linux" if self.host_os == "Linux" else "demo"

    @property
    def is_demo_mode(self) -> bool:
        return self.mode == "demo"

    @property
    def mode_banner(self) -> str:
        if self.is_demo_mode:
            return (
                f"[DEMO / CROSS-PLATFORM FALLBACK MODE] "
                f"(Host OS: {self.host_os}; running deterministic Linux parser fixtures + psutil snapshot)"
            )
        return f"[LIVE LINUX HARDWARE MODE] (Host OS: {self.host_os})"

    def _resolve_binary(self, spec: AllowListedCommand) -> str | None:
        for candidate in spec.preferred_paths:
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return candidate
        return shutil.which(spec.binary)

    def refresh_discovery(self) -> dict[str, ToolCapability]:
        """Inspect available binaries via shutil.which() and readable system interfaces."""
        if self.is_demo_mode:
            self.discovered_binaries = {cmd_id: f"demo://{spec.binary}" for cmd_id, spec in ALLOW_LISTED_COMMANDS.items()}
            self.sudo_available = True
            self.capabilities = {
                tool_id: ToolCapability(
                    tool_id=tool_id,
                    available=True,
                    mode="demo",
                    detail="Available in Cross-Platform Demo Mode (simulated Linux output + psutil host snapshot).",
                )
                for tool_id in ALLOW_LISTED_TOOLS
            }
            return self.capabilities

        # Real Linux binary discovery via shutil.which()
        self.discovered_binaries = {}
        for cmd_id, spec in ALLOW_LISTED_COMMANDS.items():
            self.discovered_binaries[cmd_id] = self._resolve_binary(spec)

        sudo_bin = shutil.which("sudo")
        is_root = hasattr(os, "geteuid") and os.geteuid() == 0
        self.sudo_available = is_root or (sudo_bin is not None)

        capabilities: dict[str, ToolCapability] = {}
        for tool_id, tool_spec in ALLOW_LISTED_TOOLS.items():
            has_primary_cmd = any(self.discovered_binaries.get(c) for c in tool_spec.primary_commands)
            has_fallback_cmd = any(self.discovered_binaries.get(c) for c in tool_spec.fallback_commands)
            has_sys_path = any(os.path.exists(p) for p in tool_spec.sysfs_or_proc_paths)

            available = has_primary_cmd or has_fallback_cmd or has_sys_path
            degraded = False
            missing_perms: list[str] = []
            notes: list[str] = []

            if tool_id == "get_memory_topology":
                if not self.discovered_binaries.get("dmidecode_memory"):
                    degraded = True
                    missing_perms.append("dmidecode binary not installed (install dmidecode for slot/max-RAM data)")
                elif not is_root and not sudo_bin:
                    degraded = True
                    missing_perms.append("sudo unavailable for dmidecode -t memory; using /proc/meminfo + free -b fallback")
            elif tool_id == "get_system_board_bios":
                if not self.discovered_binaries.get("dmidecode_bios_board") and not has_sys_path:
                    available = False
                elif not self.discovered_binaries.get("dmidecode_bios_board"):
                    notes.append("Using /sys/class/dmi/id fallback")

            if available:
                detail = "Available on Linux host."
                if notes:
                    detail = "; ".join(notes)
                elif degraded:
                    detail = "Available with non-root fallback."
            else:
                detail = "Unavailable: required binaries and sysfs/procfs interfaces were not found."

            capabilities[tool_id] = ToolCapability(
                tool_id=tool_id,
                available=available,
                mode="linux",
                detail=detail,
                degraded=degraded,
                missing_permissions=missing_perms,
            )

        self.capabilities = capabilities
        return self.capabilities

    def get_available_tool_ids(self) -> list[str]:
        """Return only tool IDs currently supported on this host."""
        return [tool_id for tool_id, cap in self.capabilities.items() if cap.available]

    def run_command(self, command_id: str) -> CommandResult:
        """Execute an allow-listed command safely with shell=False and timeout<=5s."""
        cleaned_id = validate_identifier_no_injection(command_id, kind="command_id")
        if cleaned_id not in ALLOW_LISTED_COMMANDS:
            raise SecurityViolationError(
                f"Security violation: command_id '{command_id}' is not in ALLOW_LISTED_COMMANDS."
            )

        spec = ALLOW_LISTED_COMMANDS[cleaned_id]

        if self.is_demo_mode:
            demo_out = DEMO_COMMAND_OUTPUTS.get(cleaned_id, "")
            return CommandResult(
                command_id=cleaned_id,
                ok=True,
                stdout=demo_out,
                returncode=0,
                mode="demo",
                executed_argv=[f"demo://{spec.binary}", *spec.args],
            )

        resolved_bin = self._resolve_binary(spec)
        if not resolved_bin:
            return CommandResult(
                command_id=cleaned_id,
                ok=False,
                mode="linux",
                binary_missing=True,
                error=f"Binary '{spec.binary}' was not found on PATH.",
            )

        argv: list[str]
        is_root = hasattr(os, "geteuid") and os.geteuid() == 0
        if spec.requires_sudo and not is_root:
            sudo_bin = shutil.which("sudo")
            if not sudo_bin:
                return CommandResult(
                    command_id=cleaned_id,
                    ok=False,
                    mode="linux",
                    permission_denied=True,
                    error=f"Non-root user and 'sudo' is unavailable for '{spec.binary}'.",
                )
            argv = [sudo_bin, "-n", resolved_bin, *spec.args]
        else:
            argv = [resolved_bin, *spec.args]

        try:
            proc = subprocess.run(
                argv,
                shell=False,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return CommandResult(
                command_id=cleaned_id,
                ok=False,
                mode="linux",
                executed_argv=argv,
                error=f"Command '{cleaned_id}' timed out after {self.timeout}s.",
            )
        except OSError as exc:
            return CommandResult(
                command_id=cleaned_id,
                ok=False,
                mode="linux",
                executed_argv=argv,
                error=f"Failed to execute '{cleaned_id}': {exc}",
            )

        stderr_lower = (proc.stderr or "").lower()
        permission_denied = proc.returncode != 0 and (
            "password is required" in stderr_lower
            or "permission denied" in stderr_lower
            or "a terminal is required" in stderr_lower
            or "operation not permitted" in stderr_lower
            or (spec.requires_sudo and proc.returncode == 1)
        )

        return CommandResult(
            command_id=cleaned_id,
            ok=proc.returncode == 0,
            stdout=proc.stdout or "",
            stderr=proc.stderr or "",
            returncode=proc.returncode,
            mode="linux",
            executed_argv=argv,
            permission_denied=permission_denied,
            error=None if proc.returncode == 0 else (proc.stderr.strip() or f"Exited with code {proc.returncode}"),
        )

    def read_allow_listed_file(self, path: str) -> str | None:
        """Read a strictly allow-listed procfs/etc file without shell execution."""
        if path not in ALLOW_LISTED_PROC_FILES:
            raise SecurityViolationError(f"Security violation: file '{path}' is not allow-listed.")
        if self.is_demo_mode:
            return DEMO_FILE_OUTPUTS.get(path)
        try:
            return Path(path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None

    def read_dmi_id_fields(self) -> dict[str, str]:
        """Read allow-listed attributes from /sys/class/dmi/id/."""
        if self.is_demo_mode:
            return dict(DEMO_DMI_ID)

        dmi_root = Path("/sys/class/dmi/id")
        if not dmi_root.is_dir():
            return {}

        values: dict[str, str] = {}
        for attr in sorted(ALLOW_LISTED_DMI_ATTRS):
            target = dmi_root / attr
            try:
                if target.is_file():
                    text = target.read_text(encoding="utf-8", errors="replace").strip()
                    if text:
                        values[attr] = text
            except OSError:
                continue
        return values

    def read_power_supply_sysfs(self) -> dict[str, dict[str, str]]:
        """Read allow-listed battery/AC attributes from /sys/class/power_supply/."""
        if self.is_demo_mode:
            return {k: dict(v) for k, v in DEMO_POWER_SUPPLY.items()}

        ps_root = Path("/sys/class/power_supply")
        if not ps_root.is_dir():
            return {}

        devices: dict[str, dict[str, str]] = {}
        try:
            entries = sorted(ps_root.iterdir(), key=lambda p: p.name)
        except OSError:
            return {}

        for entry in entries:
            if not entry.is_dir():
                continue
            attrs: dict[str, str] = {}
            for attr in sorted(ALLOW_LISTED_POWER_ATTRS):
                target = entry / attr
                try:
                    if target.is_file():
                        text = target.read_text(encoding="utf-8", errors="replace").strip()
                        if text:
                            attrs[attr] = text
                except OSError:
                    continue
            if attrs:
                devices[entry.name] = attrs
        return devices
