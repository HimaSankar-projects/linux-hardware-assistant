"""Deterministic regex and JSON parsers converting raw Linux hardware outputs into Pydantic schemas."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field


class CpuInfo(BaseModel):
    model_name: str = "Unknown"
    vendor: str = "Unknown"
    architecture: str = "Unknown"
    physical_cores: int | None = None
    logical_threads: int | None = None
    sockets: int | None = None
    base_mhz: float | None = None
    max_mhz: float | None = None
    min_mhz: float | None = None
    virtualization: str = "Unknown"
    caches: dict[str, str] = Field(default_factory=dict)
    flags_highlight: list[str] = Field(default_factory=list)
    data_source: str = "lscpu"
    limitations: list[str] = Field(default_factory=list)


class MemorySlot(BaseModel):
    locator: str = "Unknown"
    bank_locator: str | None = None
    populated: bool = False
    size_gb: float | None = None
    size_raw: str = "Unknown"
    memory_type: str = "Unknown"
    speed_mts: int | None = None
    configured_speed_mts: int | None = None
    form_factor: str = "Unknown"
    manufacturer: str = "Unknown"


class MemoryTopology(BaseModel):
    total_installed_gb: float | None = None
    available_gb: float | None = None
    used_gb: float | None = None
    swap_total_gb: float | None = None
    max_supported_capacity_gb: float | str = "Unknown"
    total_physical_slots: int | str = "Unknown"
    used_slots: int | str = "Unknown"
    free_slots: int | str = "Unknown"
    slots: list[MemorySlot] = Field(default_factory=list)
    data_source: str = "dmidecode"
    limitations: list[str] = Field(default_factory=list)
    suggested_command: str | None = None


class StoragePartition(BaseModel):
    name: str
    size: str = "Unknown"
    mountpoint: str | None = None


class StorageDevice(BaseModel):
    name: str
    size: str = "Unknown"
    media_type: str = "Unknown"
    transport: str = "Unknown"
    rotational: bool | None = None
    model: str = "Unknown"
    mountpoint: str | None = None
    partitions: list[StoragePartition] = Field(default_factory=list)


class FilesystemMount(BaseModel):
    filesystem: str
    size: str
    used: str
    available: str
    use_percent: str
    mounted_on: str


class StorageDevicesInfo(BaseModel):
    total_physical_disks: int = 0
    disks: list[StorageDevice] = Field(default_factory=list)
    filesystems: list[FilesystemMount] = Field(default_factory=list)
    data_source: str = "lsblk + df"
    limitations: list[str] = Field(default_factory=list)


class GpuDevice(BaseModel):
    pci_slot: str = "Unknown"
    device_class: str = "Unknown"
    vendor: str = "Unknown"
    name: str = "Unknown"
    pci_id: str | None = None
    vram_total_mb: int | str = "Unknown (shared or requires vendor driver tool)"
    vram_used_mb: int | None = None
    vram_free_mb: int | None = None
    driver_version: str | None = None
    temperature_c: float | None = None


class GpuInfo(BaseModel):
    gpus: list[GpuDevice] = Field(default_factory=list)
    data_source: str = "lspci"
    limitations: list[str] = Field(default_factory=list)


class SystemBoardBiosInfo(BaseModel):
    system_vendor: str = "Unknown"
    product_name: str = "Unknown"
    product_version: str = "Unknown"
    board_vendor: str = "Unknown"
    board_name: str = "Unknown"
    board_version: str = "Unknown"
    bios_vendor: str = "Unknown"
    bios_version: str = "Unknown"
    bios_release_date: str = "Unknown"
    chassis_type: str = "Unknown"
    data_source: str = "/sys/class/dmi/id"
    limitations: list[str] = Field(default_factory=list)


class BatteryInfo(BaseModel):
    name: str
    manufacturer: str = "Unknown"
    model_name: str = "Unknown"
    technology: str = "Unknown"
    status: str = "Unknown"
    charge_percent: int | None = None
    design_capacity_wh: float | None = None
    full_charge_capacity_wh: float | None = None
    health_percent: float | None = None
    cycle_count: int | None = None
    power_draw_watts: float | None = None
    voltage_volts: float | None = None


class ThermalSensor(BaseModel):
    chip: str
    label: str
    reading: str
    temperature_c: float | None = None
    fan_rpm: int | None = None
    high_c: float | None = None
    crit_c: float | None = None


class BatteryAndThermalsInfo(BaseModel):
    batteries: list[BatteryInfo] = Field(default_factory=list)
    ac_online: bool | None = None
    thermals: list[ThermalSensor] = Field(default_factory=list)
    data_source: str = "/sys/class/power_supply + sensors"
    limitations: list[str] = Field(default_factory=list)


class NetworkInterface(BaseModel):
    name: str
    state: str = "Unknown"
    mac_address: str = "Unknown"
    ipv4_addresses: list[str] = Field(default_factory=list)
    ipv6_addresses: list[str] = Field(default_factory=list)


class OsNetworkInfo(BaseModel):
    os_name: str = "Unknown"
    kernel_release: str = "Unknown"
    architecture: str = "Unknown"
    interfaces: list[NetworkInterface] = Field(default_factory=list)
    data_source: str = "uname + /etc/os-release + ip"
    limitations: list[str] = Field(default_factory=list)


def _safe_int(value: str | None) -> int | None:
    if not value:
        return None
    match = re.search(r"-?\d+", value.replace(",", ""))
    return int(match.group(0)) if match else None


def _safe_float(value: str | None) -> float | None:
    if not value:
        return None
    match = re.search(r"-?\d+(?:\.\d+)?", value.replace(",", "."))
    return float(match.group(0)) if match else None


def _parse_size_to_gb(raw: str | None) -> float | None:
    """Convert SMBIOS size strings like '16 GB', '8192 MB', '16384 MiB', '2048 MB' to GB."""
    if not raw:
        return None
    lowered = raw.strip().lower()
    if any(token in lowered for token in ("no module", "not installed", "unknown", "none")):
        return None
    match = re.match(r"^\s*(\d+(?:\.\d+)?)\s*(tb|tib|gb|gib|mb|mib|kb|kib)\b", lowered)
    if not match:
        return None
    val = float(match.group(1))
    unit = match.group(2)
    if unit in ("tb", "tib"):
        return round(val * 1024.0, 2)
    if unit in ("gb", "gib"):
        return round(val, 2)
    if unit in ("mb", "mib"):
        return round(val / 1024.0, 2)
    if unit in ("kb", "kib"):
        return round(val / (1024.0 * 1024.0), 4)
    return None


def parse_cpu_info(lscpu_out: str | None, proc_cpuinfo_out: str | None = None) -> CpuInfo:
    """Parse `lscpu` stdout with `/proc/cpuinfo` enrichment/fallback."""
    info = CpuInfo()
    sources: list[str] = []

    if lscpu_out and lscpu_out.strip():
        sources.append("lscpu")
        kv: dict[str, str] = {}
        for line in lscpu_out.splitlines():
            if ":" not in line:
                continue
            key, val = line.split(":", 1)
            kv[key.strip()] = val.strip()

        info.architecture = kv.get("Architecture", info.architecture)
        info.vendor = kv.get("Vendor ID", info.vendor)
        info.model_name = kv.get("Model name", info.model_name)
        info.logical_threads = _safe_int(kv.get("CPU(s)"))
        info.sockets = _safe_int(kv.get("Socket(s)")) or 1
        cores_per_socket = _safe_int(kv.get("Core(s) per socket"))
        if cores_per_socket is not None:
            info.physical_cores = cores_per_socket * (info.sockets or 1)
        info.max_mhz = _safe_float(kv.get("CPU max MHz"))
        info.min_mhz = _safe_float(kv.get("CPU min MHz"))
        info.base_mhz = _safe_float(kv.get("CPU MHz")) or info.min_mhz
        info.virtualization = kv.get("Virtualization", info.virtualization)

        for cache_key in ("L1d cache", "L1i cache", "L2 cache", "L3 cache"):
            if cache_key in kv:
                short_name = cache_key.replace(" cache", "")
                info.caches[short_name] = kv[cache_key]

    if proc_cpuinfo_out and proc_cpuinfo_out.strip():
        sources.append("/proc/cpuinfo")
        processors = 0
        cpu_cores_val: int | None = None
        core_pairs: set[tuple[str, str]] = set()
        current_phys_id = "0"
        flags_set: list[str] = []

        for line in proc_cpuinfo_out.splitlines():
            if ":" not in line:
                continue
            key, val = line.split(":", 1)
            k = key.strip().lower()
            v = val.strip()
            if k == "processor":
                processors += 1
            elif k == "model name" and info.model_name == "Unknown":
                info.model_name = v
            elif k == "vendor_id" and info.vendor == "Unknown":
                info.vendor = v
            elif k == "cpu mhz" and info.base_mhz is None:
                info.base_mhz = _safe_float(v)
            elif k == "cpu cores" and cpu_cores_val is None:
                cpu_cores_val = _safe_int(v)
            elif k == "physical id":
                current_phys_id = v
            elif k == "core id":
                core_pairs.add((current_phys_id, v))
            elif k == "cache size" and "L3" not in info.caches and "Unified" not in info.caches:
                info.caches["Cache"] = v
            elif k == "flags" and not flags_set:
                interesting = {"vmx", "svm", "avx", "avx2", "avx512f", "aes", "lm"}
                flags_set = [f for f in v.split() if f in interesting]

        if info.logical_threads is None and processors > 0:
            info.logical_threads = processors
        if info.physical_cores is None:
            if core_pairs:
                info.physical_cores = len(core_pairs)
            elif cpu_cores_val is not None:
                info.physical_cores = cpu_cores_val
        if info.virtualization == "Unknown":
            if "vmx" in flags_set:
                info.virtualization = "VT-x (from cpuinfo flags)"
            elif "svm" in flags_set:
                info.virtualization = "AMD-V (from cpuinfo flags)"
        info.flags_highlight = flags_set

    info.data_source = " + ".join(sources) if sources else "unavailable"
    if not sources:
        info.limitations.append("Neither lscpu nor /proc/cpuinfo returned CPU data.")
    return info


def parse_memory_topology(
    dmidecode_out: str | None,
    meminfo_out: str | None = None,
    free_bytes_out: str | None = None,
    dmidecode_error: str | None = None,
) -> MemoryTopology:
    """Parse `dmidecode -t memory`, `/proc/meminfo`, and `free -b` into MemoryTopology."""
    topo = MemoryTopology()
    sources: list[str] = []

    # 1. Parse free -b (most accurate for OS total/used/available bytes)
    if free_bytes_out and free_bytes_out.strip():
        sources.append("free -b")
        for line in free_bytes_out.splitlines():
            parts = line.split()
            if parts and parts[0].lower().startswith("mem:") and len(parts) >= 7:
                total_b = _safe_int(parts[1])
                used_b = _safe_int(parts[2])
                avail_b = _safe_int(parts[6])
                if total_b:
                    topo.total_installed_gb = round(total_b / (1024**3), 2)
                if used_b is not None:
                    topo.used_gb = round(used_b / (1024**3), 2)
                if avail_b is not None:
                    topo.available_gb = round(avail_b / (1024**3), 2)
            elif parts and parts[0].lower().startswith("swap:") and len(parts) >= 2:
                swap_b = _safe_int(parts[1])
                if swap_b is not None:
                    topo.swap_total_gb = round(swap_b / (1024**3), 2)

    # 2. Parse /proc/meminfo as fallback/supplement
    if meminfo_out and meminfo_out.strip():
        sources.append("/proc/meminfo")
        mem_kb: dict[str, int] = {}
        for line in meminfo_out.splitlines():
            match = re.match(r"^([A-Za-z0-9_()]+):\s+(\d+)\s*kB", line.strip())
            if match:
                mem_kb[match.group(1)] = int(match.group(2))
        if topo.total_installed_gb is None and "MemTotal" in mem_kb:
            topo.total_installed_gb = round(mem_kb["MemTotal"] / (1024**2), 2)
        if topo.available_gb is None and "MemAvailable" in mem_kb:
            topo.available_gb = round(mem_kb["MemAvailable"] / (1024**2), 2)
        if topo.used_gb is None and topo.total_installed_gb is not None and topo.available_gb is not None:
            topo.used_gb = round(topo.total_installed_gb - topo.available_gb, 2)
        if topo.swap_total_gb is None and "SwapTotal" in mem_kb:
            topo.swap_total_gb = round(mem_kb["SwapTotal"] / (1024**2), 2)

    # 3. Parse dmidecode -t memory for physical slots, speeds, DDR type, max capacity
    if dmidecode_out and dmidecode_out.strip() and "Physical Memory Array" in dmidecode_out or (
        dmidecode_out and "Memory Device" in dmidecode_out
    ):
        sources.insert(0, "dmidecode -t memory")
        blocks = re.split(r"\n(?=Handle\s+0x[0-9A-Fa-f]+)", dmidecode_out.strip())

        max_cap_total = 0.0
        declared_devices = 0
        slots: list[MemorySlot] = []

        for block in blocks:
            lines = [ln.rstrip() for ln in block.splitlines() if ln.strip()]
            if len(lines) < 2:
                continue
            section_title = lines[1].strip() if lines[0].startswith("Handle ") else lines[0].strip()
            kv: dict[str, str] = {}
            for ln in lines[1:]:
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    kv[k.strip()] = v.strip()

            if section_title == "Physical Memory Array":
                use_val = kv.get("Use", "System Memory")
                if "System Memory" in use_val:
                    cap_gb = _parse_size_to_gb(kv.get("Maximum Capacity"))
                    if cap_gb is not None:
                        max_cap_total += cap_gb
                    num_dev = _safe_int(kv.get("Number Of Devices"))
                    if num_dev is not None:
                        declared_devices += num_dev

            elif section_title == "Memory Device":
                size_raw = kv.get("Size", "Unknown")
                size_gb = _parse_size_to_gb(size_raw)
                populated = size_gb is not None and size_gb > 0
                speed = _safe_int(kv.get("Speed"))
                conf_speed = _safe_int(kv.get("Configured Memory Speed"))
                slot = MemorySlot(
                    locator=kv.get("Locator", "Unknown"),
                    bank_locator=kv.get("Bank Locator"),
                    populated=populated,
                    size_gb=size_gb,
                    size_raw=size_raw,
                    memory_type=kv.get("Type", "Unknown") if populated else "Unknown",
                    speed_mts=speed if populated else None,
                    configured_speed_mts=conf_speed if populated else None,
                    form_factor=kv.get("Form Factor", "Unknown"),
                    manufacturer=kv.get("Manufacturer", "Unknown"),
                )
                slots.append(slot)

        topo.slots = slots
        if max_cap_total > 0:
            topo.max_supported_capacity_gb = round(max_cap_total, 2)
        total_slots = declared_devices if declared_devices > 0 else len(slots)
        if total_slots > 0:
            used_count = sum(1 for s in slots if s.populated)
            topo.total_physical_slots = total_slots
            topo.used_slots = used_count
            topo.free_slots = max(0, total_slots - used_count)
        if topo.total_installed_gb is None and slots:
            summed = sum(s.size_gb for s in slots if s.size_gb)
            if summed > 0:
                topo.total_installed_gb = round(summed, 2)
    else:
        reason = dmidecode_error or "dmidecode -t memory was unavailable or lacked root/sudo privileges."
        topo.limitations.append(
            f"Physical DIMM slot count, DDR generation, speed, and maximum motherboard RAM capacity are Unknown because {reason}"
        )
        topo.suggested_command = (
            "Run 'sudo ./scripts/setup_sudoers.sh' (or grant NOPASSWD for 'sudo -n /usr/sbin/dmidecode -t memory')"
        )

    topo.data_source = " + ".join(sources) if sources else "unavailable"
    return topo


def _collect_partitions_recursive(node: dict[str, Any], out: list[StoragePartition]) -> None:
    for child in node.get("children") or []:
        child_type = str(child.get("type", "")).lower()
        if child_type in ("part", "lvm", "crypt", "raid"):
            out.append(
                StoragePartition(
                    name=str(child.get("name", "unknown")),
                    size=str(child.get("size") or "Unknown"),
                    mountpoint=child.get("mountpoint"),
                )
            )
        _collect_partitions_recursive(child, out)


def parse_storage_devices(
    lsblk_json_out: str | None,
    df_human_out: str | None = None,
) -> StorageDevicesInfo:
    """Parse `lsblk -J` and `df -h -P` into StorageDevicesInfo."""
    info = StorageDevicesInfo()
    sources: list[str] = []

    if lsblk_json_out and lsblk_json_out.strip():
        try:
            payload = json.loads(lsblk_json_out)
            sources.append("lsblk -J")
            for dev in payload.get("blockdevices", []):
                dev_type = str(dev.get("type", "")).lower()
                if dev_type != "disk":
                    continue
                tran = str(dev.get("tran") or "Unknown").lower()
                rota_raw = dev.get("rota")
                rota: bool | None = bool(rota_raw) if rota_raw is not None else None

                if tran == "nvme":
                    media_type = "NVMe SSD"
                elif rota is False:
                    media_type = f"{tran.upper()} SSD" if tran != "unknown" else "SSD"
                elif rota is True:
                    media_type = "HDD"
                else:
                    media_type = "Disk (Unknown media)"

                parts: list[StoragePartition] = []
                _collect_partitions_recursive(dev, parts)

                info.disks.append(
                    StorageDevice(
                        name=str(dev.get("name", "unknown")),
                        size=str(dev.get("size") or "Unknown"),
                        media_type=media_type,
                        transport=tran,
                        rotational=rota,
                        model=str(dev.get("model") or "Unknown").strip(),
                        mountpoint=dev.get("mountpoint"),
                        partitions=parts,
                    )
                )
            info.total_physical_disks = len(info.disks)
        except json.JSONDecodeError as exc:
            info.limitations.append(f"Failed to parse lsblk JSON output: {exc}")

    if df_human_out and df_human_out.strip():
        sources.append("df -h -P")
        lines = df_human_out.splitlines()
        for line in lines[1:]:
            parts = line.split()
            if len(parts) < 6:
                continue
            fs, size, used, avail, use_pct = parts[0], parts[1], parts[2], parts[3], parts[4]
            mounted_on = " ".join(parts[5:])
            if fs.startswith("/dev/") or mounted_on == "/":
                info.filesystems.append(
                    FilesystemMount(
                        filesystem=fs,
                        size=size,
                        used=used,
                        available=avail,
                        use_percent=use_pct,
                        mounted_on=mounted_on,
                    )
                )

    info.data_source = " + ".join(sources) if sources else "unavailable"
    if not sources:
        info.limitations.append("Neither lsblk nor df returned storage data.")
    return info


def _infer_gpu_vendor(text: str) -> str:
    lowered = text.lower()
    if re.search(r"\b(nvidia|geforce|quadro|rtx|gtx)\b", lowered):
        return "NVIDIA"
    if re.search(r"\b(amd|ati|radeon|advanced micro devices)\b", lowered):
        return "AMD"
    if re.search(r"\bintel\b", lowered):
        return "Intel"
    return "Unknown"


def parse_gpu_info(
    lspci_out: str | None,
    nvidia_smi_out: str | None = None,
) -> GpuInfo:
    """Parse `lspci -nn` and optional `nvidia-smi` CSV output into GpuInfo."""
    info = GpuInfo()
    sources: list[str] = []
    gpus: list[GpuDevice] = []

    if lspci_out and lspci_out.strip():
        sources.append("lspci -nn")
        gpu_pattern = re.compile(
            r"^([0-9a-fA-F:.]+)\s+(VGA compatible controller|3D controller|Display controller)"
            r"(?:\s+\[[0-9a-fA-F]{4}\])?:\s+(.+?)(?:\s+\[([0-9a-fA-F]{4}:[0-9a-fA-F]{4})\])?(?:\s+\(rev\s+[^)]+\))?$"
        )
        for line in lspci_out.splitlines():
            match = gpu_pattern.match(line.strip())
            if not match:
                continue
            slot, dev_class, name, pci_id = match.groups()
            gpus.append(
                GpuDevice(
                    pci_slot=slot,
                    device_class=dev_class,
                    vendor=_infer_gpu_vendor(name),
                    name=name.strip(),
                    pci_id=pci_id,
                )
            )

    if nvidia_smi_out and nvidia_smi_out.strip():
        sources.append("nvidia-smi")
        for line in nvidia_smi_out.splitlines():
            cols = [c.strip() for c in line.split(",")]
            if len(cols) < 6:
                continue
            smi_name, total_mb, used_mb, free_mb, driver_ver, temp_c = cols[:6]
            matched = next((g for g in gpus if g.vendor == "NVIDIA"), None)
            if matched is None:
                matched = GpuDevice(vendor="NVIDIA", name=smi_name, device_class="3D controller")
                gpus.append(matched)
            else:
                matched.name = smi_name or matched.name
            matched.vram_total_mb = _safe_int(total_mb) or matched.vram_total_mb
            matched.vram_used_mb = _safe_int(used_mb)
            matched.vram_free_mb = _safe_int(free_mb)
            matched.driver_version = driver_ver or None
            matched.temperature_c = _safe_float(temp_c)

    if not any(isinstance(g.vram_total_mb, int) for g in gpus) and gpus:
        info.limitations.append(
            "Dedicated VRAM size could not be read via nvidia-smi (integrated GPUs share system RAM)."
        )

    info.gpus = gpus
    info.data_source = " + ".join(sources) if sources else "unavailable"
    if not sources:
        info.limitations.append("lspci was unavailable or returned no display controllers.")
    return info


def parse_system_board_bios(
    dmidecode_out: str | None = None,
    dmi_id_fields: dict[str, str] | None = None,
) -> SystemBoardBiosInfo:
    """Parse `/sys/class/dmi/id/*` and/or `dmidecode -t baseboard,bios`."""
    info = SystemBoardBiosInfo()
    sources: list[str] = []

    if dmi_id_fields:
        sources.append("/sys/class/dmi/id")
        info.system_vendor = dmi_id_fields.get("sys_vendor", info.system_vendor)
        info.product_name = dmi_id_fields.get("product_name", info.product_name)
        info.product_version = dmi_id_fields.get("product_version", info.product_version)
        info.board_vendor = dmi_id_fields.get("board_vendor", info.board_vendor)
        info.board_name = dmi_id_fields.get("board_name", info.board_name)
        info.board_version = dmi_id_fields.get("board_version", info.board_version)
        info.bios_vendor = dmi_id_fields.get("bios_vendor", info.bios_vendor)
        info.bios_version = dmi_id_fields.get("bios_version", info.bios_version)
        info.bios_release_date = dmi_id_fields.get("bios_date", info.bios_release_date)
        info.chassis_type = dmi_id_fields.get("chassis_type", info.chassis_type)

    if dmidecode_out and dmidecode_out.strip() and (
        "BIOS Information" in dmidecode_out or "Base Board Information" in dmidecode_out
    ):
        sources.insert(0, "dmidecode -t baseboard,bios")
        blocks = re.split(r"\n(?=Handle\s+0x[0-9A-Fa-f]+)", dmidecode_out.strip())
        for block in blocks:
            lines = [ln.rstrip() for ln in block.splitlines() if ln.strip()]
            if len(lines) < 2:
                continue
            title = lines[1].strip() if lines[0].startswith("Handle ") else lines[0].strip()
            kv: dict[str, str] = {}
            for ln in lines[1:]:
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    kv[k.strip()] = v.strip()

            if title == "BIOS Information":
                info.bios_vendor = kv.get("Vendor", info.bios_vendor)
                info.bios_version = kv.get("Version", info.bios_version)
                info.bios_release_date = kv.get("Release Date", info.bios_release_date)
            elif title == "Base Board Information":
                info.board_vendor = kv.get("Manufacturer", info.board_vendor)
                info.board_name = kv.get("Product Name", info.board_name)
                info.board_version = kv.get("Version", info.board_version)

    info.data_source = " + ".join(sources) if sources else "unavailable"
    if not sources:
        info.limitations.append("Neither /sys/class/dmi/id nor dmidecode provided motherboard/BIOS data.")
    return info


def parse_battery_and_thermals(
    power_supply: dict[str, dict[str, str]] | None = None,
    sensors_out: str | None = None,
) -> BatteryAndThermalsInfo:
    """Parse `/sys/class/power_supply/*` and `sensors` output."""
    info = BatteryAndThermalsInfo()
    sources: list[str] = []

    if power_supply:
        sources.append("/sys/class/power_supply")
        for name, attrs in power_supply.items():
            dev_type = attrs.get("type", "").lower()
            if name.startswith("BAT") or dev_type == "battery":
                voltage_uv = _safe_float(attrs.get("voltage_now"))
                voltage_v = round(voltage_uv / 1_000_000.0, 2) if voltage_uv else None
                power_uw = _safe_float(attrs.get("power_now"))
                power_w = round(power_uw / 1_000_000.0, 2) if power_uw else None

                design_wh: float | None = None
                full_wh: float | None = None
                health_pct: float | None = None

                if "energy_full_design" in attrs and "energy_full" in attrs:
                    des_uwh = _safe_float(attrs.get("energy_full_design"))
                    full_uwh = _safe_float(attrs.get("energy_full"))
                    if des_uwh and des_uwh > 0 and full_uwh is not None:
                        design_wh = round(des_uwh / 1_000_000.0, 2)
                        full_wh = round(full_uwh / 1_000_000.0, 2)
                        health_pct = round((full_uwh / des_uwh) * 100.0, 1)
                elif "charge_full_design" in attrs and "charge_full" in attrs:
                    des_uah = _safe_float(attrs.get("charge_full_design"))
                    full_uah = _safe_float(attrs.get("charge_full"))
                    if des_uah and des_uah > 0 and full_uah is not None:
                        health_pct = round((full_uah / des_uah) * 100.0, 1)
                        if voltage_v:
                            design_wh = round((des_uah / 1_000_000.0) * voltage_v, 2)
                            full_wh = round((full_uah / 1_000_000.0) * voltage_v, 2)

                info.batteries.append(
                    BatteryInfo(
                        name=name,
                        manufacturer=attrs.get("manufacturer", "Unknown"),
                        model_name=attrs.get("model_name", "Unknown"),
                        technology=attrs.get("technology", "Unknown"),
                        status=attrs.get("status", "Unknown"),
                        charge_percent=_safe_int(attrs.get("capacity")),
                        design_capacity_wh=design_wh,
                        full_charge_capacity_wh=full_wh,
                        health_percent=health_pct,
                        cycle_count=_safe_int(attrs.get("cycle_count")),
                        power_draw_watts=power_w,
                        voltage_volts=voltage_v,
                    )
                )
            elif dev_type == "mains" or name.startswith(("AC", "ADP")):
                online_val = _safe_int(attrs.get("online"))
                if online_val is not None:
                    info.ac_online = online_val == 1

    if sensors_out and sensors_out.strip():
        sources.append("sensors")
        current_chip = "Unknown"
        for raw_line in sensors_out.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if ":" not in line:
                current_chip = line
                continue
            if line.startswith("Adapter:"):
                continue
            label, rest = line.split(":", 1)
            reading = rest.strip()
            temp_match = re.search(r"([+-]?\d+(?:\.\d+)?)\s*°?C", reading)
            fan_match = re.search(r"(\d+)\s*RPM", reading, re.IGNORECASE)
            high_match = re.search(r"high\s*=\s*([+-]?\d+(?:\.\d+)?)\s*°?C", reading)
            crit_match = re.search(r"crit\s*=\s*([+-]?\d+(?:\.\d+)?)\s*°?C", reading)
            if temp_match or fan_match:
                info.thermals.append(
                    ThermalSensor(
                        chip=current_chip,
                        label=label.strip(),
                        reading=reading,
                        temperature_c=float(temp_match.group(1)) if temp_match else None,
                        fan_rpm=int(fan_match.group(1)) if fan_match else None,
                        high_c=float(high_match.group(1)) if high_match else None,
                        crit_c=float(crit_match.group(1)) if crit_match else None,
                    )
                )
    else:
        info.limitations.append("lm-sensors ('sensors') output was unavailable; thermal readings omitted.")

    info.data_source = " + ".join(sources) if sources else "unavailable"
    return info


def parse_os_network_info(
    uname_out: str | None = None,
    os_release_out: str | None = None,
    ip_addr_json_out: str | None = None,
) -> OsNetworkInfo:
    """Parse `uname -srmo`, `/etc/os-release`, and `ip -j addr`."""
    info = OsNetworkInfo()
    sources: list[str] = []

    if os_release_out and os_release_out.strip():
        sources.append("/etc/os-release")
        for line in os_release_out.splitlines():
            if line.startswith("PRETTY_NAME="):
                info.os_name = line.split("=", 1)[1].strip().strip('"')
                break

    if uname_out and uname_out.strip():
        sources.append("uname")
        parts = uname_out.strip().split()
        if len(parts) >= 2:
            info.kernel_release = parts[1]
        if len(parts) >= 3:
            info.architecture = parts[2]

    if ip_addr_json_out and ip_addr_json_out.strip():
        try:
            payload = json.loads(ip_addr_json_out)
            sources.append("ip -j addr")
            for iface in payload:
                ipv4: list[str] = []
                ipv6: list[str] = []
                for addr in iface.get("addr_info", []):
                    fam = addr.get("family")
                    local = addr.get("local")
                    prefix = addr.get("prefixlen")
                    formatted = f"{local}/{prefix}" if local and prefix is not None else str(local)
                    if fam == "inet" and local:
                        ipv4.append(formatted)
                    elif fam == "inet6" and local:
                        ipv6.append(formatted)
                info.interfaces.append(
                    NetworkInterface(
                        name=str(iface.get("ifname", "unknown")),
                        state=str(iface.get("operstate", "UNKNOWN")),
                        mac_address=str(iface.get("address", "Unknown")),
                        ipv4_addresses=ipv4,
                        ipv6_addresses=ipv6,
                    )
                )
        except json.JSONDecodeError as exc:
            info.limitations.append(f"Failed to parse ip -j addr JSON output: {exc}")

    info.data_source = " + ".join(sources) if sources else "unavailable"
    return info
