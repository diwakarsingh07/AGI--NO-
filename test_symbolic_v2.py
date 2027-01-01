"""Tests for Sovereign V2: Universal Tokenizer, Verified Data Gen & Symbolic Transformer."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from sovereign.math_data_gen import generate_split
from sovereign.symbolic_tokenizer import UniversalSymbolicTokenizer, verify_roundtrip
from sovereign.symbolic_transformer import (
    SymbolicTransformer,
    evaluate_unseen,
    load_int8_module,
    make_config,
    save_int8_module,
    train_symbolic_transformer,
)


class SymbolicV2Tests(unittest.TestCase):
    def test_universal_tokenizer_roundtrip_and_size(self) -> None:
        tok = UniversalSymbolicTokenizer()
        rep = verify_roundtrip(tok)
        self.assertTrue(rep["passed"], f"Roundtrip failed: {rep['failures']}")
        self.assertLess(tok.vocab_size, 512)
        with tempfile.TemporaryDirectory() as tmp:
            meta = tok.save(Path(tmp) / "tokenizer.json")
            self.assertLess(meta["bytes"], 15_000)
            loaded = UniversalSymbolicTokenizer.load(meta["path"])
            self.assertEqual(loaded.vocab_hash, tok.vocab_hash)

    def test_generator_verified_and_zero_ood_overlap(self) -> None:
        tr, tr_s = generate_split(40, seed=11, ood=False, strict_verify=True)
        self.assertEqual(len(tr), 40)
        self.assertEqual(tr_s["rejected_by_verifier"], 0)
        tr_prompts = {r["prompt"] for r in tr}
        tid, tid_s = generate_split(20, seed=444, ood=False, exclude_prompts=tr_prompts, strict_verify=True)
        self.assertEqual(len(tid), 20)
        self.assertEqual(tid_s["rejected_by_verifier"], 0)
        tid_prompts = {r["prompt"] for r in tid}
        te, te_s = generate_split(20, seed=777, ood=True, exclude_prompts=tr_prompts | tid_prompts, strict_verify=True)
        self.assertEqual(len(te), 20)
        self.assertEqual(te_s["rejected_by_verifier"], 0)
        self.assertEqual(len(tr_prompts & tid_prompts), 0)
        self.assertEqual(len(tr_prompts & {r["prompt"] for r in te}), 0)
        self.assertEqual(len(tid_prompts & {r["prompt"] for r in te}), 0)

    def test_transformer_presets_sizes(self) -> None:
        tok = UniversalSymbolicTokenizer()
        p_mvp = SymbolicTransformer(make_config("mvp", tok.vocab_size)).num_parameters()
        p_15m = SymbolicTransformer(make_config("small_15m", tok.vocab_size)).num_parameters()
        p_30m = SymbolicTransformer(make_config("med_30m", tok.vocab_size)).num_parameters()
        self.assertTrue(500_000 <= p_mvp <= 2_000_000, f"mvp={p_mvp}")
        self.assertTrue(12_000_000 <= p_15m <= 18_500_000, f"15m={p_15m}")
        self.assertTrue(25_000_000 <= p_30m <= 36_000_000, f"30m={p_30m}")

    def test_mvp_train_int8_export_hash_gate_and_eval(self) -> None:
        tok = UniversalSymbolicTokenizer()
        tr, _ = generate_split(48, seed=101, ood=False, strict_verify=True)
        te, _ = generate_split(8, seed=202, ood=True, exclude_prompts={r["prompt"] for r in tr}, strict_verify=True)
        model, info = train_symbolic_transformer(
            tr, tok, preset="mvp", steps=25, batch_size=16, lr=2e-3, device="cpu", log_every=0,
        )
        self.assertLess(info["loss_end"], info["loss_start"])

        with tempfile.TemporaryDirectory() as tmp:
            mod_path = Path(tmp) / "mod_001_math_v2.bin"
            bmeta = save_int8_module(model, tok, mod_path, domain="math")
            self.assertLess(bmeta["file_mb"], 2.5)
            reloaded, hdr = load_int8_module(mod_path, tok, device="cpu")
            self.assertEqual(hdr["tokenizer_hash"], tok.vocab_hash)

            # Mismatched tokenizer MUST be rejected
            bad_tok = UniversalSymbolicTokenizer(extra_tokens=["__bad_tok__"])
            with self.assertRaises(ValueError):
                load_int8_module(mod_path, bad_tok, device="cpu")

            ev = evaluate_unseen(reloaded, tok, te, max_eval=8, max_new_tokens=64)
            self.assertEqual(ev["n_unseen"], 8)
            self.assertIn("exact_acc", ev)

    def test_colab_notebook_valid(self) -> None:
        nb = json.loads(Path("SYMBOLIC_MATH_Colab.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 4)


if __name__ == "__main__":
    unittest.main()
