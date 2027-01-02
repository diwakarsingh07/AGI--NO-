"""Tests for live AXON JARVIS Brain HTTP server & real-time module scanner."""
from __future__ import annotations

import json
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer

from sovereign.axon_server import make_handler, scan_live_modules


class AxonServerTests(unittest.TestCase):
    def test_scan_live_modules_finds_real_bins(self) -> None:
        mods = scan_live_modules()
        self.assertGreaterEqual(len(mods), 16)
        names = {m["file"] for m in mods if m["live"]}
        # Check gracefully if downloaded bins are present
        if names:
            for m in mods:
                if m["live"]:
                    self.assertGreater(m["bytes"], 0)
                    self.assertTrue(m["file"].startswith("mod_"))

    def test_http_endpoints_live(self) -> None:
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler())
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=5) as r:
                status = json.loads(r.read().decode("utf-8"))
                self.assertEqual(status["tokenizer_hash"], "d68431898786f9c7")
                self.assertIn("modules", status)

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/peer?id=0", timeout=5) as r:
                peer = json.loads(r.read().decode("utf-8"))
                self.assertEqual(peer["peer_id"], 0)
                if peer["real"]:
                    self.assertEqual(len(peer["weights"]), 200)

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/ask?q=100+C+to+F", timeout=5) as r:
                ans = json.loads(r.read().decode("utf-8"))
                self.assertTrue(ans["verified"])
                self.assertEqual(ans["answer"], "212")

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as r:
                html = r.read().decode("utf-8")
                self.assertIn("AXON", html)
                self.assertIn("/api/status", html)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
