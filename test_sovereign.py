"""Integration & unit tests for Sovereign Modular AGI (Phases 1-4)."""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from sovereign.base_bus import train_and_freeze_bus
from sovereign.build import build_kernel
from sovereign.cluster_scale import export_cluster_manifest
from sovereign.data_factory import generate_c_systems_dataset, generate_math_dataset, generate_physics_dataset
from sovereign.format_io import read_module_header
from sovereign.plasticity import SkillLibrary, attach_fast_lora, sleep_consolidate_module
from sovereign.router import train_and_export_router
from sovereign.self_play import run_self_play
from sovereign.skin import SovereignSkin
from sovereign.train_module import evaluate_module_on_disk, train_specialist_module
from sovereign.verifier import verify_c_compile_and_run, verify_physics_law, verify_sympy_identity


class SovereignAllPhasesTests(unittest.TestCase):
    def test_verifiers_real(self):
        self.assertTrue(verify_sympy_identity("(x + 2)**2", "x**2 + 4*x + 4")["ok"])
        self.assertFalse(verify_sympy_identity("x + 1", "x + 2")["ok"])
        c_ok = verify_c_compile_and_run('#include <stdio.h>\nint main(void){printf("42");return 0;}', "42")
        self.assertTrue(c_ok["ok"])
        c_bad = verify_c_compile_and_run('int main(void){int x=1; return 0;}')
        self.assertFalse(c_bad["ok"])
        self.assertTrue(verify_physics_law("kinetic_energy", {"m": 4.0, "v": 5.0}, 50.0)["ok"])

    def test_end_to_end_all_four_phases(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kernel = build_kernel(root / "bin")
            self.assertTrue(kernel.is_file())

            math_ds = generate_math_dataset(10)
            c_ds = generate_c_systems_dataset()
            phys_ds = generate_physics_dataset()
            self.assertTrue(all(r["verified"] for r in math_ds + c_ds + phys_ds))

            texts = list(dict.fromkeys([r["input"] for r in math_ds + c_ds + phys_ds] + [r["output"] for r in math_ds + c_ds + phys_ds]))
            bus_io, meta = train_and_freeze_bus(texts, out_path=root / "base_io.npz", steps=180)
            self.assertTrue(meta["gate_passed"])

            m1 = root / "mod_001.bin"
            m2 = root / "mod_002.bin"
            m3 = root / "mod_003.bin"
            train_specialist_module(1, 1, "mod_001_math", math_ds, bus_io, m1, hidden_dim=128, steps=120)
            before = evaluate_module_on_disk(m1, math_ds, bus_io)["int8_eval_cosine"]

            train_specialist_module(2, 2, "mod_002_c", c_ds, bus_io, m2, hidden_dim=128, steps=120)
            train_specialist_module(3, 3, "mod_003_phys", phys_ds, bus_io, m3, hidden_dim=128, steps=120)
            after = evaluate_module_on_disk(m1, math_ds, bus_io)["int8_eval_cosine"]
            self.assertEqual(before, after)

            # Real C kernel benchmark (mmap + 20-hop stability)
            bproc = subprocess.run([str(kernel), "--bench", "20", str(m1), str(m2), str(m3)], capture_output=True, text=True, check=True)
            brep = json.loads(bproc.stdout.strip())
            self.assertEqual(brep["nonfinite_hops"], 0)
            self.assertGreaterEqual(brep["min_norm"], 0.5)
            self.assertLessEqual(brep["max_norm"], 2.0)

            # Router + LoRA + Sleep consolidation
            r_meta = train_and_export_router([(m1, math_ds), (m2, c_ds), (m3, phys_ds)], bus_io, root / "router.bin", steps=150)
            self.assertGreaterEqual(r_meta["top1_accuracy"], 0.8)

            lora = attach_fast_lora(m1, [{"input": "math integral", "output": "math verified"}], bus_io, rank=4, steps=30)
            self.assertEqual(read_module_header(lora["lora_bin_path"])["has_lora"], 1)

            slp = sleep_consolidate_module(m1, math_ds, [{"input": "math test", "output": "math ok"}], bus_io, steps=30)
            self.assertIn("promoted", slp)

            # Skin + Self-Play + Cluster Manifest
            skin = SovereignSkin(kernel, bus_io, root / "router.bin", [m1, m2, m3])
            lib = SkillLibrary(root / "skills.db")
            sp_res = run_self_play(skin, lib, audit_path=root / "audit.jsonl")
            self.assertEqual(sp_res["verified"], sp_res["total"])

            cm = export_cluster_manifest(bus_io.contract_hash, root / "cluster.json")
            self.assertEqual(cm["modules_planned"], 10)


if __name__ == "__main__":
    unittest.main()
