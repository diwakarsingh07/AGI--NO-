"""Phase 4: RAM-safe Translator Skin connecting text/bus <-> kernel_bus C runtime <-> Reality Sandbox."""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .base_bus import FrozenBusIO
from .format_io import BUS_DIM
from .verifier import verify_c_compile_and_run, verify_physics_law, verify_sympy_identity


class SovereignSkin:
    """Routes human queries through frozen bus[1024] -> C mmap kernel -> verified tool execution."""

    def __init__(
        self,
        kernel_bin: Path | str,
        bus_io: FrozenBusIO,
        router_bin: Path | str,
        mod_paths: list[Path | str],
    ) -> None:
        self.kernel_bin = Path(kernel_bin)
        self.bus_io = bus_io
        self.router_bin = Path(router_bin)
        self.mod_paths = [Path(p) for p in mod_paths]

    def run_bus_inference(self, query: str, max_hops: int = 12, tau: float = 0.85) -> dict[str, Any]:
        vec = self.bus_io.encode(query)
        with tempfile.TemporaryDirectory() as tmp:
            in_f = Path(tmp) / "in.f32"
            out_f = Path(tmp) / "out.f32"
            in_f.write_bytes(vec.astype(np.float32).tobytes())
            cmd = [
                str(self.kernel_bin),
                "--run", str(in_f), str(out_f), str(self.router_bin),
                str(max_hops), str(tau),
                *[str(p) for p in self.mod_paths],
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
            if proc.returncode != 0:
                return {"ok": False, "error": (proc.stderr or proc.stdout).strip()}
            meta = json.loads(proc.stdout.strip().splitlines()[-1])
            out_vec = np.frombuffer(out_f.read_bytes(), dtype=np.float32, count=BUS_DIM)
            meta["ok"] = True
            meta["output_norm"] = round(float(np.linalg.norm(out_vec)), 4)
            return meta

    def answer(self, query: str, verify_spec: dict[str, Any] | None = None) -> dict[str, Any]:
        route_info = self.run_bus_inference(query)
        result: dict[str, Any] = {"query": query, "kernel": route_info, "verified": False}
        if verify_spec:
            kind = verify_spec.get("kind")
            if kind == "sympy":
                result["verification"] = verify_sympy_identity(verify_spec["lhs"], verify_spec["rhs"])
                result["verified"] = bool(result["verification"]["ok"])
            elif kind == "c":
                result["verification"] = verify_c_compile_and_run(verify_spec["code"], verify_spec.get("expected", ""))
                result["verified"] = bool(result["verification"]["ok"])
            elif kind == "physics":
                result["verification"] = verify_physics_law(verify_spec["law"], verify_spec["values"], verify_spec["expected"])
                result["verified"] = bool(result["verification"]["ok"])
        return result
