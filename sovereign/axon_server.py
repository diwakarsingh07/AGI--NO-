"""Live AXON JARVIS Brain HTTP Server (zero external dependencies).

Serves the 3D WebGL2 `AXON_Sovereign_Live.html` visualizer wired to:
  - `/api/status` : Real-time scan of all `mod_*.bin` brains (auto-detects new bricks!)
  - `/api/peer?id=N` : Real 200 trained weights from `micro_swarm_10k.bin`
  - `/api/ask?q=...` : Live verified query via `sovereign.unified_runtime`
"""
from __future__ import annotations

import argparse
import json
import struct
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from .unified_runtime import SovereignUnifiedRuntime

ROOT = Path(__file__).resolve().parent.parent
HTML_PATH = ROOT / "sovereign" / "web" / "AXON_Sovereign_Live.html"
SWARM_PATH = ROOT / "sovereign" / "artifacts" / "micro_swarm_10k.bin"

KNOWN_MODULES: list[tuple[str, str, str]] = [
    ("mod_001_math_v2.bin", "Math Core", "A · Math"),
    ("mod_002_math_adv.bin", "Math Adv (ODE/Eig/Stats)", "A · Math"),
    ("mod_003_logic_sat.bin", "Logic & SAT", "A · Math"),
    ("mod_004_lean_proof.bin", "Lean 4 Proofs", "A · Math"),
    ("mod_002_physics.bin", "Physics Core", "B · Physics"),
    ("mod_006_physics_modern.bin", "Modern Physics", "B · Physics"),
    ("mod_007_space_astro.bin", "Space & Astro", "B · Physics"),
    ("mod_008_chem.bin", "Chemistry", "C · Bio/Chem"),
    ("mod_009_bio.bin", "Biology", "C · Bio/Chem"),
    ("mod_010_materials_nuc.bin", "Materials & Nuclear", "C · Bio/Chem"),
    ("mod_011_cs_theory.bin", "CS Theory", "D · CS/Code"),
    ("mod_012_electronics.bin", "Electronics", "D · CS/Code"),
    ("mod_013_code_py_c.bin", "Code (Py/C11)", "D · CS/Code"),
    ("mod_014_graphics_3d.bin", "3D Graphics/Canvas", "D · CS/Code"),
    ("mod_015_mechanics_eng.bin", "Mechanical Eng", "E · Mech/Bot"),
    ("mod_016_robotics_ctrl.bin", "Robotics & Ctrl", "E · Mech/Bot"),
]

SEARCH_ROOTS: list[Path] = [
    Path("D:/"),
    ROOT / "sovereign" / "artifacts",
    ROOT / "sovereign" / "models",
]


def _read_stxf_header(bin_path: Path) -> dict[str, Any]:
    try:
        with bin_path.open("rb") as f:
            magic = f.read(4)
            if magic != b"STXF":
                return {}
            hdr_len = struct.unpack("<I", f.read(4))[0]
            return json.loads(f.read(hdr_len).decode("utf-8"))
    except Exception:
        return {}


def _record_best(found: dict[str, Path], bp: Path) -> None:
    prev = found.get(bp.name)
    if prev is None or bp.stat().st_size > prev.stat().st_size:
        found[bp.name] = bp


def scan_live_modules() -> list[dict[str, Any]]:
    """Discover all real `mod_*.bin` files across known artifact locations (preferring largest)."""
    found: dict[str, Path] = {}
    for base in SEARCH_ROOTS:
        if not base.is_dir():
            continue
        # Only inspect targeted subdirs on D:\ to stay fast (< 50 ms)
        if base == Path("D:/"):
            for child in base.glob("mod_*"):
                if child.is_dir():
                    for bp in child.rglob("mod_*.bin"):
                        _record_best(found, bp)
        else:
            for bp in base.rglob("mod_*.bin"):
                _record_best(found, bp)

    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for fname, label, cluster in KNOWN_MODULES:
        seen.add(fname)
        if fname in found:
            bp = found[fname]
            hdr = _read_stxf_header(bp)
            out.append({
                "file": fname,
                "label": label,
                "cluster": cluster,
                "live": True,
                "bytes": bp.stat().st_size,
                "mb": round(bp.stat().st_size / (1024 * 1024), 2),
                "params": hdr.get("params", 0),
                "tokenizer_hash": hdr.get("tokenizer_hash", ""),
                "path": str(bp),
            })
        else:
            out.append({
                "file": fname,
                "label": label,
                "cluster": cluster,
                "live": False,
                "bytes": 0,
                "mb": 0.0,
                "params": 0,
                "tokenizer_hash": "",
                "path": "",
            })

    # Also surface any brand-new custom `mod_*.bin` added later!
    for fname, bp in sorted(found.items()):
        if fname in seen:
            continue
        hdr = _read_stxf_header(bp)
        out.append({
            "file": fname,
            "label": fname.replace(".bin", ""),
            "cluster": "Custom",
            "live": True,
            "bytes": bp.stat().st_size,
            "mb": round(bp.stat().st_size / (1024 * 1024), 2),
            "params": hdr.get("params", 0),
            "tokenizer_hash": hdr.get("tokenizer_hash", ""),
            "path": str(bp),
        })
    return out


_SWARM_CACHE: np.ndarray | None = None


def read_peer_weights(peer_id: int) -> dict[str, Any]:
    """Return real 200 int8 weights for peer `peer_id` from `micro_swarm_10k.bin`."""
    global _SWARM_CACHE
    pid = max(0, min(9999, int(peer_id)))
    if not SWARM_PATH.is_file():
        return {"real": False, "peer_id": pid, "weights": [], "reason": "micro_swarm_10k.bin not found"}
    if _SWARM_CACHE is None:
        raw = SWARM_PATH.read_bytes()
        # Extract tail 10,000 * 200 bytes if header is present
        needed = 10000 * 200
        if len(raw) >= needed:
            _SWARM_CACHE = np.frombuffer(raw[-needed:], dtype=np.int8).reshape(10000, 200).copy()
        else:
            return {"real": False, "peer_id": pid, "weights": [], "reason": "unexpected swarm file size"}
    raw_w = _SWARM_CACHE[pid]
    w = raw_w.astype(np.float32) / 127.0
    dom_names = ("math", "physics", "logic", "conversions")
    domain = dom_names[min(3, pid // 2500)]
    return {
        "real": True,
        "peer_id": pid,
        "domain": domain,
        "byte_offset": int(pid * 200),
        "raw_int8": [int(x) for x in raw_w],
        "weights": [round(float(x), 4) for x in w],
        "stats": {
            "min": int(raw_w.min()),
            "max": int(raw_w.max()),
            "mean_abs": round(float(np.abs(w).mean()), 4),
            "nonzero": int(np.count_nonzero(raw_w)),
        },
    }


_RUNTIME = SovereignUnifiedRuntime()


def make_handler() -> type[BaseHTTPRequestHandler]:
    class AxonHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, obj: dict[str, Any], status: int = 200) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                body = HTML_PATH.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/status":
                mods = scan_live_modules()
                live_mods = [m for m in mods if m["live"]]
                self._send_json({
                    "timestamp": time.time(),
                    "tokenizer_hash": "d68431898786f9c7",
                    "live_count": len(live_mods),
                    "total_known": len(mods),
                    "total_live_mb": round(sum(m["mb"] for m in live_mods), 2),
                    "swarm_present": SWARM_PATH.is_file(),
                    "swarm_bytes": SWARM_PATH.stat().st_size if SWARM_PATH.is_file() else 0,
                    "modules": mods,
                })
                return

            if parsed.path == "/api/peer":
                qs = urllib.parse.parse_qs(parsed.query)
                pid = int(qs.get("id", ["0"])[0])
                self._send_json(read_peer_weights(pid))
                return

            if parsed.path == "/api/ask":
                qs = urllib.parse.parse_qs(parsed.query)
                q = (qs.get("q", [""])[0]).strip()
                if not q:
                    self._send_json({"verified": False, "reason": "empty_query"}, status=400)
                    return
                res = _RUNTIME.solve(q, use_cache=True)
                self._send_json(res)
                return

            self._send_json({"error": "not_found"}, status=404)

    return AxonHandler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), make_handler())
    print(f"AXON JARVIS Brain live at http://{args.host}:{args.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
