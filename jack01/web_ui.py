"""Track 6 (T055): Zero-dependency local browser dashboard UI (< 30 MB RAM)."""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from v151.agency import system_health
from v151.live import LiveAgent


_HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>JARVIS Jack-01 Local UI</title>
<style>
  body { font-family: system-ui, sans-serif; background: #0d1117; color: #e6edf3; max-width: 820px; margin: 24px auto; padding: 0 16px; }
  h1 { color: #58a6ff; font-size: 1.4rem; }
  #log { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 12px; height: 380px; overflow-y: auto; white-space: pre-wrap; font-size: 0.92rem; }
  .row { display: flex; gap: 8px; margin-top: 12px; }
  input { flex: 1; padding: 10px; border-radius: 6px; border: 1px solid #30363d; background: #0d1117; color: #e6edf3; }
  button { padding: 10px 18px; border-radius: 6px; border: none; background: #238636; color: #fff; cursor: pointer; font-weight: 600; }
  #stats { font-size: 0.85rem; color: #8b949e; margin-bottom: 10px; }
</style>
</head>
<body>
  <h1>JARVIS Jack-01 · Local Control</h1>
  <div id="stats">Loading system stats...</div>
  <div id="log">Ready. Try: health | files | Solve 4*x - 7 = 25 for x | remember Earth | orbits | Sun</div>
  <div class="row">
    <input id="q" placeholder="Ask JARVIS anything..." onkeydown="if(event.key==='Enter')send()">
    <button onclick="send()">Send</button>
  </div>
<script>
async function refresh() {
  const r = await fetch('/api/status');
  const d = await r.json();
  document.getElementById('stats').textContent =
    `OS: ${d.health.os} | Free RAM: ${d.health.ram ? d.health.ram.available_mb + ' MB' : 'n/a'} | Memory: ${d.memory.episodes} episodes, ${d.memory.facts} facts`;
}
async function send() {
  const inp = document.getElementById('q');
  const text = inp.value.trim();
  if (!text) return;
  inp.value = '';
  const log = document.getElementById('log');
  log.textContent += '\\n\\nYou> ' + text;
  const r = await fetch('/api/ask', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({prompt:text})});
  const d = await r.json();
  log.textContent += `\\n[${d.route}] ${d.text}`;
  log.scrollTop = log.scrollHeight;
  refresh();
}
refresh();
</script>
</body>
</html>"""


def serve_ui(host: str = "127.0.0.1", port: int = 8765, offline: bool = True) -> None:
    agent = LiveAgent(offline=offline)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: Any) -> None:
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/api/status":
                self._send_json(200, {"health": system_health("."), "memory": agent.memory.stats()})
                return
            body = _HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            if self.path != "/api/ask":
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8", errors="ignore")
            data = json.loads(raw or "{}")
            out = agent.handle(str(data.get("prompt", "")))
            self._send_json(200, out)

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"JARVIS Jack-01 UI running at http://{host}:{port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
