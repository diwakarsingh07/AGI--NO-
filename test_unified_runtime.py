"""Tests for Sovereign V2.3: KV-cache parity, safe SymPy sandbox & Unified 3-Tier Runtime."""
from __future__ import annotations

import unittest
from pathlib import Path

from sovereign.math_data_gen import generate_split
from sovereign.symbolic_tokenizer import UniversalSymbolicTokenizer
from sovereign.symbolic_transformer import (
    SymbolicTransformer,
    make_config,
)
from sovereign.unified_runtime import (
    DEFAULT_MOD_DIR,
    SovereignUnifiedRuntime,
    safe_sympy_eval,
)


class UnifiedRuntimeTests(unittest.TestCase):
    def test_kv_cache_exact_parity_with_uncached(self) -> None:
        tok = UniversalSymbolicTokenizer()
        model = SymbolicTransformer(make_config("mvp", tok.vocab_size))
        model.eval()
        p_ids = tok.encode("<Q> [calculus] diff: 9*exp(7*x) ", add_bos=True, add_eos=False)
        uncached = model.generate(p_ids, eos_id=tok.eos_id, max_new_tokens=24, use_cache=False)
        cached = model.generate(p_ids, eos_id=tok.eos_id, max_new_tokens=24, use_cache=True)
        self.assertEqual(cached, uncached)

    def test_safe_sympy_blocks_unsafe_expressions(self) -> None:
        ok, _ = safe_sympy_eval("__import__('os').system('echo hacked')")
        self.assertFalse(ok)
        ok2, val2 = safe_sympy_eval("diff(9*exp(7*x), x)")
        self.assertTrue(ok2)
        self.assertEqual(val2, "63*exp(7*x)")

    def test_tier1_reflex_instant(self) -> None:
        rt = SovereignUnifiedRuntime(mod_dir=Path("nonexistent_dir_for_test"))
        r1 = rt.solve("100 C to F")
        self.assertTrue(r1["verified"])
        self.assertEqual(r1["answer"], "212")
        self.assertEqual(r1["tier"], "tier1_reflex")
        r2 = rt.solve("17 * 23 + 9")
        self.assertTrue(r2["verified"])
        self.assertEqual(r2["answer"], "400")

    def test_data_gen_symbolic_lhs_fix(self) -> None:
        recs, stats = generate_split(60, seed=42, ood=False, strict_verify=True)
        self.assertEqual(len(recs), 60)
        self.assertEqual(stats["rejected_by_verifier"], 0)
        for r in recs:
            if r["task"] == "solve":
                self.assertIn("solve(Eq(", r["lhs"])
            if r["task"] == "integrate":
                self.assertIn("integrate(", r["lhs"])

    @unittest.skipUnless(
        (DEFAULT_MOD_DIR / "mod_001_math_v2.bin").is_file(),
        "Downloaded 15M mod_001_math_v2.bin not present on this machine",
    )
    def test_live_15m_cortex_with_kv_cache(self) -> None:
        rt = SovereignUnifiedRuntime(mod_dir=DEFAULT_MOD_DIR)
        r = rt.solve("diff 9*exp(7*x)", use_cache=True)
        self.assertTrue(r["verified"])
        self.assertEqual(r["answer"], "63*exp(7*x)")
        self.assertIn("tier2_cortex", r["tier"])

        # Fidelity guard MUST catch mutated 4-digit OOD input (gcd(1071, 462) -> gcd(101, 42))
        r_gcd = rt.solve("gcd(1071, 462)", use_cache=True)
        if r_gcd.get("plan_lhs") != "gcd(1071, 462)":
            self.assertFalse(r_gcd["verified"])
            self.assertEqual(r_gcd["tier"], "tier2_cortex_fidelity_rejected")


if __name__ == "__main__":
    unittest.main()
