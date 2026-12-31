"""Tests verifying Bottleneck #2 (BusToSwarmBridge) & Bottleneck #4 (Real Skill Harvester)."""
import unittest
from pathlib import Path

from sovereign.base_bus import FrozenBusIO
from sovereign.bus_bridge import BusToSwarmBridge, detect_domain_hint, extract_numbers
from sovereign.skill_harvester import (
    harvest_local_books,
    harvest_real_c_skills,
    harvest_real_sympy_skills,
)


class BridgeAndHarvesterTests(unittest.TestCase):
    def test_dual_channel_bridge_lossless_and_domain_band(self):
        # Load existing frozen bus if present, else train a tiny deterministic one
        bus_path = Path("sovereign/artifacts/base_io.npz")
        if bus_path.is_file():
            bus_io = FrozenBusIO.load(bus_path)
        else:
            from sovereign.base_bus import train_and_freeze_bus
            import tempfile
            with tempfile.TemporaryDirectory() as tmp:
                bus_io, _ = train_and_freeze_bus(
                    ["compute kinetic energy mass 4 velocity 5", "solve derivative x**2"],
                    out_path=Path(tmp) / "b.npz",
                    steps=20,
                )

        bridge = BusToSwarmBridge(bus_io)
        text = "Compute kinetic energy for mass 4.5 kg and velocity 10 m/s without losing exact digits."
        pkt = bridge.encode_packet(text)
        self.assertEqual(pkt.bus.shape, (1024,))
        self.assertEqual(pkt.swarm_vec.shape, (16,))
        self.assertEqual(pkt.domain_hint, "physics")
        self.assertEqual(pkt.numbers, [4.5, 10.0])
        self.assertEqual(pkt.scratch, text)
        self.assertEqual(detect_domain_hint("Check XOR truth table for true and false"), "logic")
        self.assertEqual(extract_numbers("x=-3.5, y=42"), [-3.5, 42.0])

    def test_real_sympy_gcc_and_books_harvester(self):
        sympy_s = harvest_real_sympy_skills()
        self.assertGreaterEqual(len(sympy_s), 20)
        self.assertTrue(all(s["verified"] and s["source"] == "sympy_verified" for s in sympy_s))

        c_s = harvest_real_c_skills()
        self.assertGreaterEqual(len(c_s), 5)
        self.assertTrue(all(s["verified"] and s["source"] == "gcc_verified" for s in c_s))

        if Path("D:/AGI_V1/raw_data").is_dir():
            books = harvest_local_books("D:/AGI_V1/raw_data", max_chunks_per_file=20)
            self.assertGreater(len(books), 20)


if __name__ == "__main__":
    unittest.main()
