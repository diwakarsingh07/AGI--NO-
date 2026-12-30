"""Pillar 3: Active Laptop & Web Agency (zero-bloat OS sensors + safe file/web tools)."""
from __future__ import annotations

import ctypes
import os
import platform
import shutil
import webbrowser
from pathlib import Path
from typing import Any, Callable, Optional


def _windows_ram_mb() -> Optional[dict[str, int]]:
    if os.name != "nt":
        return None
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            mb = 1024 * 1024
            return {
                "total_mb": int(stat.ullTotalPhys // mb),
                "available_mb": int(stat.ullAvailPhys // mb),
                "percent_used": int(stat.dwMemoryLoad),
            }
    except Exception:
        return None
    return None


def system_health(path: str = ".") -> dict[str, Any]:
    """Read real OS, CPU count, RAM, and disk status with zero external dependencies."""
    usage = shutil.disk_usage(path)
    gb = 1024 ** 3
    info: dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_cores": os.cpu_count() or 1,
        "disk_total_gb": round(usage.total / gb, 2),
        "disk_free_gb": round(usage.free / gb, 2),
    }
    ram = _windows_ram_mb()
    if ram:
        info["ram"] = ram
    return info


def list_files(directory: str = ".", pattern: str = "*", limit: int = 30) -> list[dict[str, Any]]:
    """List files in a local directory safely (read-only)."""
    root = Path(directory).expanduser().resolve()
    if not root.is_dir():
        return []
    out = []
    for p in sorted(root.glob(pattern)):
        if p.name.startswith("."):
            continue
        out.append({
            "name": p.name,
            "type": "dir" if p.is_dir() else "file",
            "size": p.stat().st_size if p.is_file() else 0,
        })
        if len(out) >= limit:
            break
    return out


def read_text_file(file_path: str, max_chars: int = 2000) -> dict[str, Any]:
    """Read a text file snippet safely (blocks huge binaries)."""
    p = Path(file_path).expanduser().resolve()
    if not p.is_file():
        return {"ok": False, "error": f"File not found: {p}"}
    if p.stat().st_size > 1_000_000:
        return {"ok": False, "error": "File exceeds 1 MB safe read limit."}
    text = p.read_text(encoding="utf-8", errors="ignore")
    return {"ok": True, "path": str(p), "preview": text[:max_chars], "truncated": len(text) > max_chars}


def open_url_safe(url: str, confirm_fn: Optional[Callable[[str], bool]] = None) -> dict[str, Any]:
    """Open an http/https URL in the laptop browser after explicit confirmation."""
    if not url.startswith(("http://", "https://")):
        return {"opened": False, "reason": "Only http:// and https:// URLs are allowed."}
    if confirm_fn is not None and not confirm_fn(f"Open URL in browser: {url}?"):
        return {"opened": False, "reason": "Cancelled by user."}
    webbrowser.open(url)
    return {"opened": True, "url": url}
