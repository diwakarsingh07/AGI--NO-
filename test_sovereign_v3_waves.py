"""Comprehensive test suite for Sovereign V3 Wave 1 + 2 + 3."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from sovereign.symbolic_tokenizer import UniversalSymbolicTokenizer, verify_roundtrip
from sovereign.symbolic_transformer import load_int8_module, save_int8_module, train_symbolic_transformer
from sovereign.verifiers import VERIFY_DISPATCH, WAVE_MODULES
from sovereign.verifiers.wave1_verifier import verify_logic_sat, verify_math_adv, verify_physics_modern, verify_space_astro
from sovereign.verifiers.wave2_verifier import verify_bio, verify_chem, verify_cs_theory, verify_electronics, verify_materials_nuc
from sovereign.verifiers.wave3_verifier import verify_c11_code, verify_code_py_c, verify_graphics_3d, verify_lean_proof, verify_mechanics_eng, verify_robotics_ctrl
from sovereign.wave_data_gen import MODULE_GEN, generate_module_dataset, generate_module_split


class TestSovereignV3Waves(unittest.TestCase):
    def test_tokenizer_frozen_hash_unchanged(self) -> None:
        tok = UniversalSymbolicTokenizer()
        self.assertEqual(tok.vocab_hash, "d68431898786f9c7")
        self.assertEqual(tok.vocab_size, 412)
        rt = verify_roundtrip(tok)
        self.assertTrue(rt["passed"])

    def test_all_14_modules_registered(self) -> None:
        expected = set(WAVE_MODULES[1]) | set(WAVE_MODULES[2]) | set(WAVE_MODULES[3])
        self.assertEqual(len(expected), 14)
        self.assertEqual(set(VERIFY_DISPATCH.keys()), expected)
        self.assertEqual(set(MODULE_GEN.keys()), expected)

    def test_all_14_generators_disjoint_and_zero_rejected(self) -> None:
        all_mods = list(WAVE_MODULES[1]) + list(WAVE_MODULES[2]) + list(WAVE_MODULES[3])
        with tempfile.TemporaryDirectory() as td:
            for idx, mod in enumerate(all_mods):
                rep = generate_module_dataset(
                    mod,
                    Path(td) / mod,
                    n_train=40,
                    n_test_id=15,
                    n_test_ood=15,
                    seed=2027 + idx * 17,
                )
                self.assertEqual(rep["shared_tokenizer_hash"], "d68431898786f9c7", mod)
                self.assertEqual(rep["train"]["rejected"], 0, mod)
                self.assertEqual(rep["test_id_unseen"]["rejected"], 0, mod)
                self.assertEqual(rep["test_ood"]["rejected"], 0, mod)
                self.assertEqual(rep["overlap_train_id"], 0, mod)
                self.assertEqual(rep["overlap_train_ood"], 0, mod)
                self.assertEqual(rep["overlap_id_ood"], 0, mod)
                self.assertEqual(rep["train"]["n"], 40, mod)
                self.assertEqual(rep["test_id_unseen"]["n"], 15, mod)
                self.assertEqual(rep["test_ood"]["n"], 15, mod)

    def test_adversarial_wave1_verifiers_reject_invalid(self) -> None:
        self.assertFalse(verify_math_adv("Matrix([[1,0,0],[0,2,0],[0,0,3]]).det()", "999", "det3")["valid"])
        self.assertFalse(verify_logic_sat("And(A, B)", "Or(A, B)", "to_cnf")["valid"])
        self.assertFalse(verify_logic_sat("Or(A, Not(A))", "False", "is_tautology")["valid"])
        self.assertFalse(verify_logic_sat("And(A, Not(A))", "SAT", "sat_check")["valid"])
        self.assertFalse(verify_physics_modern("1 - 900/300", "-2.0", "carnot_eff")["valid"])
        self.assertFalse(verify_physics_modern("0.5", "0.5", "lorentz_gamma")["valid"])
        self.assertFalse(verify_space_astro("-10.0", "-10.0", "tsiolkovsky_dv")["valid"])
        self.assertFalse(verify_space_astro("-2.0", "-2.0", "doppler_z")["valid"])

    def test_adversarial_wave2_verifiers_reject_invalid(self) -> None:
        self.assertFalse(verify_chem("H2 + O2 -> H2O", "2 H2 + O2 -> H2O", "balance_eq")["valid"])
        self.assertTrue(verify_chem("H2 + O2 -> H2O", "2 H2 + O2 -> 2 H2O", "balance_eq")["valid"])
        self.assertFalse(verify_chem("-20.0", "-20.0", "pH")["valid"])
        self.assertFalse(verify_bio("ACGT", "AAAA", "dna_complement")["valid"])
        self.assertFalse(verify_bio("AUGUUU", "MM", "translate_codon")["valid"])
        self.assertTrue(verify_bio("AUGUUU", "MF", "translate_codon")["valid"])
        self.assertFalse(verify_bio("2*0.9*0.9", "1.62", "hardy_weinberg")["valid"])
        self.assertFalse(verify_materials_nuc("semf(120, 304)", "99.9", "semf_superheavy")["valid"])
        self.assertFalse(verify_cs_theory("[(0,1,4),(1,2,3)]|0->2", "99", "dijkstra_dist")["valid"])
        self.assertTrue(verify_cs_theory("[(0,1,4),(1,2,3)]|0->2", "7", "dijkstra_dist")["valid"])
        self.assertFalse(verify_cs_theory("twos(500, 8)", "00000000", "twos_comp")["valid"])
        self.assertFalse(verify_electronics("-50", "-50", "series_r")["valid"])

    def test_adversarial_wave3_verifiers_and_real_gcc(self) -> None:
        self.assertFalse(verify_code_py_c("x", "def f(:\n pass", "py_bad")["valid"])
        self.assertFalse(verify_code_py_c("x", "import os\ndef f(): return 1", "py_bad")["valid"])
        self.assertFalse(verify_c11_code("int broken( { return 1; }", compile_check=True)["valid"])
        # Compile real generated C11 snippets with gcc -std=c11 -Wall -Wextra -Werror
        recs, _ = generate_module_split("mod_013_code_py_c", 30, seed=99, ood=True)
        c_recs = [r for r in recs if r["task"].startswith("c_")]
        self.assertGreater(len(c_recs), 0)
        for r in c_recs:
            res = verify_c11_code(r["rhs"], compile_check=True)
            self.assertTrue(res["valid"], f"gcc failed on {r['rhs']}: {res}")

        self.assertFalse(verify_graphics_3d("bad", "<html>no script</html>", "orbit_canvas")["valid"])
        self.assertFalse(verify_mechanics_eng("1.5", "1.5", "otto_eff")["valid"])
        self.assertFalse(verify_robotics_ctrl("fk2(1,1,0,0)", "(99, 99)", "fk_2dof")["valid"])
        self.assertFalse(verify_lean_proof("x + 1 = x + 2", "by ring", "ring_comm")["valid"])
        self.assertFalse(verify_lean_proof("x + y = y + x", "ring", "ring_comm")["valid"])
        self.assertTrue(verify_lean_proof("(2*x + 3*y)**2 = 4*x**2 + 12*x*y + 9*y**2", "by ring", "ring_sq")["valid"])

    def test_mvp_smoke_train_save_reload_wave_module(self) -> None:
        tok = UniversalSymbolicTokenizer()
        recs, _ = generate_module_split("mod_008_chem", 24, seed=42, ood=False)
        model, info = train_symbolic_transformer(recs, tok, preset="mvp", steps=2, batch_size=8, lr=1e-3, device="cpu")
        self.assertEqual(info["params"], model.num_parameters())
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "mod_008_chem.bin"
            meta = save_int8_module(model, tok, p, domain="chem")
            self.assertEqual(meta["tokenizer_hash"], "d68431898786f9c7")
            reloaded, hdr = load_int8_module(p, tok, device="cpu")
            self.assertEqual(hdr["domain"], "chem")
            self.assertEqual(hdr["tokenizer_hash"], "d68431898786f9c7")
            self.assertEqual(reloaded.num_parameters(), model.num_parameters())

    def test_colab_notebooks_valid_json_and_modules(self) -> None:
        root = Path(__file__).parent
        for wave in (1, 2, 3):
            nb_path = root / f"SOVEREIGN_V3_WAVE{wave}_Colab.ipynb"
            self.assertTrue(nb_path.is_file(), str(nb_path))
            data = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertEqual(data["nbformat"], 4)
            text = json.dumps(data)
            for mod in WAVE_MODULES[wave]:
                self.assertIn(mod, text, f"{mod} missing from {nb_path.name}")
            self.assertIn("d68431898786f9c7", text)

    def test_regression_security_and_verifier_bypasses(self) -> None:
        # 1. No Python eval() escape allowed in any wave numeric verifier
        payload = "().__class__.__base__.__subclasses__() and 1.0"
        self.assertFalse(verify_physics_modern(payload, "1.0", "lorentz_force")["valid"])
        self.assertFalse(verify_space_astro(payload, "1.0", "kepler_period")["valid"])
        self.assertFalse(verify_chem(payload, "1.0", "molar_mass")["valid"])
        self.assertFalse(verify_bio(payload, "1.0", "michaelis_menten")["valid"])
        self.assertFalse(verify_materials_nuc(payload, "1.0", "q_value")["valid"])
        self.assertFalse(verify_electronics(payload, "1.0", "series_r")["valid"])
        self.assertFalse(verify_mechanics_eng(payload, "1.0", "torque")["valid"])
        self.assertFalse(verify_robotics_ctrl(payload, "1.0", "pid_step")["valid"])

        # 2. Chemistry equation balancing must match input species
        self.assertFalse(verify_chem("H2 + O2 -> H2O", "C -> C", "balance_eq")["valid"])
        self.assertTrue(verify_chem("(3x) H2 + O2 -> H2O", "6 H2 + 3 O2 -> 6 H2O", "balance_eq")["valid"])

        # 3. Punnett ratio must actually validate lhs cross
        self.assertFalse(verify_bio("COMPLETELY_INVALID", "1:2:1", "punnett_ratio")["valid"])
        self.assertFalse(verify_bio("AA x AA", "1:2:1", "punnett_ratio")["valid"])
        self.assertTrue(verify_bio("Aa x Aa", "1:2:1", "punnett_ratio")["valid"])

        # 4. Lean proof must reject non-equations
        self.assertFalse(verify_lean_proof("totally garbage no equals", "by ring", "ring_comm")["valid"])

        # 5. ODE1 must verify LHS function matches f(x)
        self.assertFalse(
            verify_math_adv("dsolve(Eq(diff(f(x), x) + 3*f(x), 0), f(x))", "Eq(x, C1*exp(-3*x))", "ode1")["valid"]
        )
        self.assertTrue(
            verify_math_adv("dsolve(Eq(diff(f(x), x) + 3*f(x), 0), f(x))", "Eq(f(x), C1*exp(-3*x))", "ode1")["valid"]
        )

    def test_regression_scale_and_seq_len_budgets(self) -> None:
        from sovereign.symbolic_transformer import PRESETS

        tok = UniversalSymbolicTokenizer()
        # mod_004_lean_proof previously saturated at 400 unique ID prompts
        recs_lean, s_lean = generate_module_split("mod_004_lean_proof", 600, seed=7, ood=False)
        self.assertEqual(s_lean["n"], 600)
        self.assertEqual(s_lean["rejected"], 0)

        # mod_013_code_py_c must fit inside small_15m (max_seq_len=256)
        recs_code, s_code = generate_module_split("mod_013_code_py_c", 100, seed=11, ood=True)
        self.assertEqual(s_code["rejected"], 0)
        self.assertLessEqual(
            max(len(tok.encode(r["prompt"] + r["target"])) for r in recs_code),
            PRESETS["small_15m"]["max_seq_len"],
        )

        # mod_014_graphics_3d must have 3 distinct tasks, no TDZ bug, and fit in long_15m (640)
        recs_gfx, s_gfx = generate_module_split("mod_014_graphics_3d", 60, seed=13, ood=True)
        self.assertEqual(s_gfx["rejected"], 0)
        self.assertEqual({r["task"] for r in recs_gfx}, {"orbit_canvas", "pendulum_canvas", "wave_canvas"})
        for r in recs_gfx:
            self.assertNotIn("const c=c.getContext", r["answer"])
            self.assertLessEqual(
                len(tok.encode(r["prompt"] + r["target"])),
                PRESETS["long_15m"]["max_seq_len"],
            )


if __name__ == "__main__":
    unittest.main()
