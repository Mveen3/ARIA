"""Live machine introspection — the questions an index cannot answer.

The knowledge index knows what is *written* on the machine: source files,
documents, configuration. It knows nothing about what the machine is *doing* —
which service just failed, why the fans are loud, where the disk went, what the
kernel logged at boot. Those answers are only in live command output, so the
assistant needs a way to collect them.

Every report here is a fixed list of read-only commands. The topic name selects
a list; nothing from the model is ever interpolated into a command line, so this
tool cannot be turned into arbitrary execution by a clever argument. Anything
outside these canned reports goes through ``run_shell``, where the safety review
and the approval prompt apply.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import platform

import psutil

# topic → (description, [(label, argv), …]). argv lists, never shell strings:
# there is no shell to inject into.
REPORTS: dict[str, tuple[str, list[tuple[str, list[str]]]]] = {
    "overview": ("OS, kernel, hostname and uptime", [
        ("os", ["cat", "/etc/os-release"]),
        ("kernel", ["uname", "-a"]),
        ("uptime", ["uptime", "-p"]),
        ("booted", ["uptime", "-s"]),
    ]),
    "cpu": ("Processor model, cores and current frequency", [
        ("lscpu", ["lscpu"]),
        ("load", ["cat", "/proc/loadavg"]),
    ]),
    "memory": ("RAM and swap use, and the biggest consumers", [
        ("free", ["free", "-h"]),
        ("top-processes", ["ps", "-eo", "pid,comm,%mem,rss", "--sort=-%mem"]),
    ]),
    "disk": ("Filesystem use, partitions and mount points", [
        ("df", ["df", "-h", "-x", "tmpfs", "-x", "devtmpfs"]),
        ("lsblk", ["lsblk", "-o", "NAME,SIZE,FSTYPE,MOUNTPOINT,MODEL"]),
    ]),
    "audio": ("Audio endpoints and their current routing", [
        ("devices", ["wpctl", "status"]),
        ("outputs", ["pactl", "list", "short", "sinks"]),
    ]),
    "camera": ("Camera devices visible to the system", [
        ("video devices", ["v4l2-ctl", "--list-devices"]),
    ]),
    "display": ("Display modes and graphics drivers", [
        ("modes", ["xrandr", "--current"]),
        ("graphics", ["lspci", "-k", "-nn", "-d", "::0300"]),
    ]),
    "gpu": ("Graphics hardware, drivers and VRAM use", [
        ("nvidia", ["nvidia-smi"]),
        ("pci", ["lspci", "-nn"]),
    ]),
    "network": ("Interfaces, addresses, routes and listening sockets", [
        ("addresses", ["ip", "-brief", "address"]),
        ("routes", ["ip", "route"]),
        ("dns", ["resolvectl", "status"]),
        ("listening", ["ss", "-tulpn"]),
    ]),
    "wifi": ("Wireless connection state", [
        ("devices", ["nmcli", "device", "status"]),
        ("connection", ["nmcli", "-f", "GENERAL,WIFI-PROPERTIES", "device", "show"]),
    ]),
    "services": ("systemd units: failed, and what is running", [
        ("failed", ["systemctl", "--failed", "--no-pager"]),
        ("running", ["systemctl", "list-units", "--type=service", "--state=running",
                     "--no-pager", "--no-legend"]),
    ]),
    "logs": ("Errors from the current boot", [
        ("errors", ["journalctl", "-p", "err", "-b", "--no-pager", "-n", "60"]),
    ]),
    "boot-logs": ("Kernel ring buffer (needs permission on some systems)", [
        ("dmesg", ["dmesg", "--level=err,warn", "-T"]),
    ]),
    "packages": ("Installed packages and recent changes", [
        ("count", ["dpkg-query", "-f", "${binary:Package}\n", "-W"]),
        ("recent", ["tail", "-n", "40", "/var/log/apt/history.log"]),
    ]),
    "battery": ("Battery health and power draw", [
        ("acpi", ["acpi", "-V"]),
        ("upower", ["upower", "-i", "/org/freedesktop/UPower/devices/battery_BAT0"]),
    ]),
    "temperature": ("Thermal sensors and fan speeds", [
        ("sensors", ["sensors"]),
    ]),
    "processes": ("The most CPU-hungry processes right now", [
        ("top", ["ps", "-eo", "pid,user,%cpu,%mem,etime,comm", "--sort=-%cpu"]),
    ]),
    "startup": ("What runs at login and at boot", [
        ("enabled-units", ["systemctl", "list-unit-files", "--state=enabled",
                           "--no-pager", "--no-legend"]),
        ("user-units", ["systemctl", "--user", "list-unit-files", "--state=enabled",
                        "--no-pager", "--no-legend"]),
    ]),
}

# Reports whose raw output is long; keep the head so the context stays usable.
_LINE_CAPS = {"packages": 30, "services": 40, "processes": 20, "network": 40,
              "startup": 40, "gpu": 30, "cpu": 30, "memory": 20}


@dataclass(frozen=True)
class ReportSection:
    label: str
    output: str
    ok: bool


def available_topics() -> str:
    return ", ".join(sorted(REPORTS))


def describe_topics() -> str:
    return "\n".join(f"  {name:12s} {description}"
                     for name, (description, _) in sorted(REPORTS.items()))


def _summary(topic: str) -> str:
    """One computed line stating the number the question is usually about.

    Raw tool output is ambiguous to a small model in a way it is not to a person:
    asked how much memory is free, it reads the "free" column of ``free -h``
    (516 MiB — the kernel's unused pages) rather than "available" (4.2 GiB — what
    a program can actually get), and reports a machine in crisis. Computing the
    answer here removes the ambiguity instead of hoping the model resolves it.
    """
    try:
        if topic == "overview":
            return f"{platform.system()} {platform.release()} on {platform.machine()}, {psutil.cpu_count()} logical CPUs."
        if topic == "network":
            devices = psutil.net_if_stats()
            return "Active interfaces: " + ", ".join(name for name, info in devices.items() if info.isup)
        if topic == "camera" and Path("/sys/class/video4linux").is_dir():
            return "Detected video endpoints: " + (", ".join(sorted(
                p.name for p in Path("/sys/class/video4linux").glob("video*"))) or "none")
        if topic == "display":
            connected = []
            for status in sorted(Path("/sys/class/drm").glob("card*-*/status")):
                try:
                    if status.read_text().strip() == "connected":
                        connected.append(status.parent.name)
                except OSError:
                    continue
            if connected:
                return "Connected display connectors reported by the kernel: " + ", ".join(connected)
        if topic == "battery":
            battery = psutil.sensors_battery()
            if battery is not None:
                supply = {True: "on AC power", False: "on battery"}.get(battery.power_plugged, "power source unknown")
                return f"Battery charge {battery.percent:.0f}%, {supply}."
        if topic == "memory":
            memory = psutil.virtual_memory()
            swap = psutil.swap_memory()
            return (f"SUMMARY: {memory.available / 2**30:.1f} GiB of "
                    f"{memory.total / 2**30:.1f} GiB RAM is available to programs "
                    f"({100 - memory.percent:.0f}% free); swap {swap.used / 2**30:.1f} "
                    f"GiB used of {swap.total / 2**30:.1f} GiB. 'available' is the "
                    "number that matters, not the 'free' column.")
        if topic == "disk":
            import shutil

            usage = shutil.disk_usage(Path.home().anchor)
            return (f"SUMMARY: {Path.home().anchor} has {usage.free / 2**30:.0f} GiB free of "
                    f"{usage.total / 2**30:.0f} GiB "
                    f"({usage.used / usage.total * 100:.0f}% used).")
        if topic == "cpu":
            import os

            if not hasattr(os, "getloadavg"):
                return f"CPU utilization {psutil.cpu_percent(interval=0.1):.0f}% across {os.cpu_count()} logical CPUs."
            load = os.getloadavg()
            return (f"SUMMARY: load average {load[0]:.2f} over 1 minute across "
                    f"{os.cpu_count()} logical CPUs.")
    except Exception:
        return ""
    return ""


def collect(topic: str, executor) -> str:
    """Run one report and return its text, or an explanation of what failed."""
    entry = REPORTS.get(topic)
    if entry is None:
        return (f"Unknown topic '{topic}'. Available topics:\n{describe_topics()}")

    _description, commands = entry
    system = platform.system()
    if system != "Linux":
        native = {
            "Darwin": {
                "audio": ["system_profiler", "SPAudioDataType"],
                "camera": ["system_profiler", "SPCameraDataType"],
                "display": ["system_profiler", "SPDisplaysDataType"],
                "gpu": ["system_profiler", "SPDisplaysDataType"],
                "battery": ["pmset", "-g", "batt"],
                "processes": ["ps", "-A", "-o", "pid,pcpu,comm"],
                "wifi": ["networksetup", "-listallhardwareports"],
            },
            "Windows": {
                "audio": ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                          "Get-CimInstance Win32_SoundDevice | Select-Object Name,Status"],
                "camera": ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                           "Get-PnpDevice -PresentOnly -Class Camera | Select-Object FriendlyName,Status"],
                "display": ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                            "Get-CimInstance Win32_VideoController | Select-Object Name,CurrentRefreshRate,DriverVersion"],
                "wifi": ["netsh.exe", "wlan", "show", "interfaces"],
                "processes": ["tasklist.exe", "/FO", "TABLE"],
                "gpu": ["nvidia-smi"],
            },
        }.get(system, {}).get(topic)
        commands = [(topic, native)] if native else []
    cap = _LINE_CAPS.get(topic)
    sections: list[str] = []
    summary = _summary(topic)
    if summary:
        sections.append(summary)
    for label, argv in commands:
        result = executor.run_report(argv, timeout_s=4)
        body = result.combined()
        if not result.ok:
            sections.append(f"### {label}\nDiagnostic unavailable.")
            continue
        if cap:
            body = _head(body, cap)
        if body:
            sections.append(f"### {label}\n{body}")

    if not sections:
        return (f"No output for '{topic}' — the commands it uses are not available "
                "on this machine.")
    return "\n\n".join(sections)


def _head(text: str, lines: int) -> str:
    parts = text.splitlines()
    if len(parts) <= lines:
        return text
    return "\n".join(parts[:lines]) + f"\n… ({len(parts) - lines} more lines)"
