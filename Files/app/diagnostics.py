"""Read process telemetry with the operating system's local facilities."""

from pathlib import Path
import sys
from time import process_time


def process_resources():
    """Return process CPU seconds and memory measurements in bytes when available."""
    current = peak = None
    try:
        if sys.platform == "win32":
            current, peak = _windows_memory()
        elif sys.platform.startswith("linux"):
            current, peak = _linux_memory()
        elif sys.platform == "darwin":
            import resource
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except (OSError, ValueError, AttributeError):
        pass
    return {"cpu_seconds": process_time(), "memory_bytes": current, "peak_memory_bytes": peak}


def _linux_memory():
    fields = {}
    with Path("/proc/self/status").open(encoding="ascii") as handle:
        for line in handle:
            key, _, value = line.partition(":")
            if key in ("VmRSS", "VmHWM"):
                fields[key] = int(value.split()[0]) * 1024
    return fields.get("VmRSS"), fields.get("VmHWM")


def _windows_memory():
    from ctypes import POINTER, Structure, WinDLL, byref, c_size_t, sizeof
    from ctypes.wintypes import BOOL, DWORD, HANDLE

    class ProcessMemoryCounters(Structure):
        _fields_ = [
            ("cb", DWORD),
            ("PageFaultCount", DWORD),
            ("PeakWorkingSetSize", c_size_t),
            ("WorkingSetSize", c_size_t),
            ("QuotaPeakPagedPoolUsage", c_size_t),
            ("QuotaPagedPoolUsage", c_size_t),
            ("QuotaPeakNonPagedPoolUsage", c_size_t),
            ("QuotaNonPagedPoolUsage", c_size_t),
            ("PagefileUsage", c_size_t),
            ("PeakPagefileUsage", c_size_t),
        ]

    kernel32 = WinDLL("Kernel32")
    psapi = WinDLL("Psapi")
    get_current_process = kernel32.GetCurrentProcess
    get_current_process.argtypes = []
    get_current_process.restype = HANDLE
    get_memory = psapi.GetProcessMemoryInfo
    get_memory.argtypes = [HANDLE, POINTER(ProcessMemoryCounters), DWORD]
    get_memory.restype = BOOL
    counters = ProcessMemoryCounters(cb=sizeof(ProcessMemoryCounters))
    if not get_memory(get_current_process(), byref(counters), counters.cb):
        return None, None
    return counters.WorkingSetSize, counters.PeakWorkingSetSize
