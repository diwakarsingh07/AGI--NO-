"""Tests for Sovereign V2.4: Physics verifier, 4-digit gcd math gen, zero-drift shared tokenizer."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from sovereign.math_data_gen import generate_split
from sovereign.physics_data_gen import generate_physics_split
from sovereign.symbolic_tokenizer import UniversalSymbolicTokenizer
from sovereign.symbolic_transformer import load_int8_module, save_int8_module, train_symbolic_transformer
from sovereign.unified_runtime import DEFAULT_MOD_DIR
from sovereign.verifiers.physics_verifier import (
    check_dimensional_equality,
    check_nuclear_conservation,
    semf_binding_energy_per_nucleon,
)


class PhysicsV24Tests(unittest.TestCase):
    def test_dimensional_analysis_gate(self) -> None:
        self.assertTrue(check_dimensional_equality("F", "m*a")["valid"])
        self.assertTrue(check_dimensional_equality("KE", "0.5*m*v**2")["valid"])
        self.assertTrue(check_dimensional_equality("v_esc", "sqrt(2*G*M/R)")["valid"])
        self.assertTrue(check_dimensional_equality("T_orb", "2*pi*sqrt(R**3/(G*M))")["valid"])
        self.assertFalse(check_dimensional_equality("F", "m*v")["valid"])
        self.assertFalse(check_dimensional_equality("KE", "m*v")["valid"])

    def test_nuclear_conservation_and_semf(self) -> None:
        # D + T -> He-4 + n
        self.assertTrue(check_nuclear_conservation([(1, 2), (1, 3)], [(2, 4), (0, 1)])["valid"])
        self.assertFalse(check_nuclear_conservation([(1, 2), (1, 3)], [(2, 4), (1, 1)])["valid"])
        fe56 = semf_binding_energy_per_nucleon(26, 56)
        self.assertTrue(8.5 <= fe56 <= 9.0, f"Fe-56 B/A={fe56}")
        # Superheavy candidate Z=120, N=184 (A=304)
        ubn = semf_binding_energy_per_nucleon(120, 304)
        self.assertTrue(5.0 <= ubn <= 8.5, f"Ubn-304 B/A={ubn}")

    def test_physics_data_gen_disjoint_and_verified(self) -> None:
        tr, tr_s = generate_physics_split(45, seed=123, ood=False)
        self.assertEqual(len(tr), 45)
        self.assertEqual(tr_s["rejected"], 0)
        self.assertGreater(tr_s["dim_checked"], 10)
        tr_p = {r["prompt"] for r in tr}
        tood, tood_s = generate_physics_split(18, seed=999, ood=True, exclude_prompts=tr_p)
        self.assertEqual(len(tood), 18)
        self.assertEqual(tood_s["rejected"], 0)
        self.assertEqual(len(tr_p & {r["prompt"] for r in tood}), 0)

    def test_math_gen_includes_multidigit_gcd(self) -> None:
        recs, stats = generate_split(200, seed=7, ood=False, strict_verify=True)
        self.assertEqual(stats["rejected_by_verifier"], 0)
        gcd_recs = [r for r in recs if r["task"] == "gcd"]
        self.assertTrue(any(len(s) >= 3 for r in gcd_recs for s in r["lhs"].replace(",", " ").replace(")", " ").split() if s.isdigit()))

    def test_shared_tokenizer_physics_mvp_zero_drift_on_math(self) -> None:
        tok = UniversalSymbolicTokenizer()
        math_bin = DEFAULT_MOD_DIR / "mod_001_math_v2.bin"
        before_sha = hashlib.sha256(math_bin.read_bytes()).hexdigest() if math_bin.is_file() else None

        tr, _ = generate_physics_split(36, seed=55, ood=False)
        model, info = train_symbolic_transformer(
            tr, tok, preset="mvp", steps=15, batch_size=12, lr=2e-3, device="cpu", log_every=0,
        )
        self.assertLess(info["loss_end"], info["loss_start"])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "mod_002_physics.bin"
            save_int8_module(model, tok, p, domain="physics")
            reloaded, hdr = load_int8_module(p, tok, device="cpu")
            self.assertEqual(hdr["tokenizer_hash"], tok.vocab_hash)
            self.assertEqual(hdr["domain"], "physics")
            self.assertIsNotNone(reloaded)

        if before_sha is not None:
            after_sha = hashlib.sha256(math_bin.read_bytes()).hexdigest()
            self.assertEqual(before_sha, after_sha)

    def test_physics_colab_notebook_valid(self) -> None:
        nb = json.loads(Path("SOVEREIGN_PHYSICS_Colab.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 5)


if __name__ == "__main__":
    unittest.main()
