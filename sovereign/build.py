"""Build script for Phase 1 C kernel (kernel_bus.exe / kernel_bus)."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path


def build_kernel(out_dir: Path | str | None = None) -> Path:
    src_dir = Path(__file__).resolve().parent
    target_dir = Path(out_dir) if out_dir else (src_dir / "bin")
    target_dir.mkdir(parents=True, exist_ok=True)
    exe_name = "kernel_bus.exe" if os.name == "nt" else "kernel_bus"
    out_bin = target_dir / exe_name

    cmd = [
        "gcc", "-O2", "-std=c11", "-Wall", "-Werror", "-Wextra",
        str(src_dir / "kernel_bus.c"),
        str(src_dir / "mmap_loader.c"),
        "-lm",
        "-o", str(out_bin),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"GCC build failed:\n{proc.stderr}\n{proc.stdout}")
    return out_bin


def build_micro_swarm_kernel(out_dir: Path | str | None = None) -> Path:
    src_dir = Path(__file__).resolve().parent
    target_dir = Path(out_dir) if out_dir else (src_dir / "bin")
    target_dir.mkdir(parents=True, exist_ok=True)
    exe_name = "micro_swarm_c.exe" if os.name == "nt" else "micro_swarm_c"
    out_bin = target_dir / exe_name

    cmd = [
        "gcc", "-O2", "-std=c11", "-Wall", "-Werror", "-Wextra",
        str(src_dir / "micro_swarm_c.c"),
        "-lm",
        "-o", str(out_bin),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"GCC micro_swarm build failed:\n{proc.stderr}\n{proc.stdout}")
    return out_bin


if __name__ == "__main__":
    p = build_kernel()
    p2 = build_micro_swarm_kernel()
    print(f"Built cleanly: {p} & {p2}")
