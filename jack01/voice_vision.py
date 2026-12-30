"""Track 9 (T082, T084): Zero-install Windows TTS voice & optional screen capture."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any


def speak_text(text: str, dry_run: bool = False) -> dict[str, Any]:
    """T082: Speak short text aloud on Windows using built-in System.Speech (zero pip deps)."""
    clean = text.replace('"', "'").replace("\n", " ").strip()[:300]
    if not clean:
        return {"spoke": False, "reason": "Empty text"}
    if dry_run or os.name != "nt":
        return {"spoke": False, "dry_run": dry_run, "os": os.name, "text": clean}
    ps = (
        "Add-Type -AssemblyName System.Speech; "
        f"(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{clean}')"
    )
    proc = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=15)
    return {"spoke": proc.returncode == 0, "text": clean}


def capture_screen(out_path: str | Path = "v149_data/screen.png") -> dict[str, Any]:
    """T084: Capture the primary display if PIL.ImageGrab is available."""
    try:
        from PIL import ImageGrab
    except ImportError:
        return {"captured": False, "reason": "Pillow (PIL.ImageGrab) not installed."}
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    img = ImageGrab.grab()
    img.save(str(dest))
    return {"captured": True, "path": str(dest), "size": list(img.size)}
